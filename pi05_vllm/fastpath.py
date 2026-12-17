"""Fast lane: one CUDA graph per prompt-length bucket around the loaded vLLM model (Phase 1 of the plan).

vLLM's per-request path (renderer, IO and multimodal processors, scheduler, pooling runner, blocking waits)
costs ~4 ms, more than the whole latency target, so this path bypasses it. vLLM still loads the model,
registers the plugin and provides the kernels; LLM.encode stays available as the reference path.

Per call:
  host    tokenize (SentencePiece, ~16 us), write images / token ids / prompt length / noise into ONE pinned
          staging buffer, one H2D copy, replay one CUDA graph, one D2H copy, spin on an event;
  graph   SigLIP + projector -> text embeddings -> 18 Gemma layers with our own bidirectional attention
          (K/V read in place from the stash) -> the denoise loop (the pooler's own code).

Prompt lengths are padded to multiples of 16 tokens, as vLLM's capture sizes pad them, so every GEMM sees the
same M as on the vLLM path; the true length P lives in device memory, so padded keys are masked and one graph
serves every length in its bucket. The kernels are the vLLM path's own (vision tower, linear layers, FA2 with
the same arguments, rope_stash, the expert), except the fused norm and GeGLU kernels, which reproduce
Inductor's fp32 math but not necessarily its reduction order (pi05_vllm/ops/prefix_kernels.py).

Noise: explicit `noise` reproduces a request exactly; otherwise a host numpy generator draws it (a `seed`
gives a reproducible draw, but not the same values as the vLLM path's GPU generator).

Lossy levers (Phase 3; pi05_vllm/lossy.py): `lossy=LossyConfig(...)` fixes the step grid, the SigLIP patch rows and
the image tokens kept for one Pi05FastPath; several instances can share one model (graphs never run concurrently).
Kept tokens keep their original RoPE positions, so two lengths travel in the staging buffer: slot_len (prefix K/V
slots actually written, P') and pos_len (the position of the first suffix token, P = 512 + T as in the full model).
The lossless default has P' = P and runs the same kernels as before. A `weights=` artifact (pi05_vllm/quant_apply.py)
is swapped into the shared model before any call or capture of a lane that needs it (one dict lookup per call when
it is already active).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from pi05_vllm import token_select
from pi05_vllm.lossy import PROP_BIAS, LossyConfig, vit_layer_groups
from pi05_vllm.ops.dense_attn import DEFAULT_PREFIX_ATTN_CONFIG, PrefixAttention, vllm_encoder_attn_settings
from pi05_vllm.ops.expert_attn import TritonExpertAttention
from pi05_vllm.ops.act_quant import add_rmsnorm_fp8, gelu_mul_fp8
from pi05_vllm.ops.prefix_kernels import add_rmsnorm, gelu_mul
from pi05_vllm.ops.rope_stash import get_stash, rope_stash

TEXT_BUCKET_STEP = 16


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m



def pool2x2_rows(h: torch.Tensor, n_img: int, seq: int) -> torch.Tensor:
    """merge=vit:K: [n_img * seq, D] rows of n_img square patch grids -> [n_img * seq / 4, D] means of 2x2 cells in fp32,
    row-major over the cells (pool2's order: pi05_train/model.py pool2x2, token_select.pool2)."""
    g = int(round(seq ** 0.5))
    d = h.shape[-1]
    return (h.view(n_img, g // 2, 2, g // 2, 2, d).float().mean(dim=(2, 4))
            .reshape(n_img * seq // 4, d).to(h.dtype).contiguous())

class Pi05FastPath:
    record_h: dict[int, torch.Tensor] | None = None  # Gemma layer -> [rows, 2048] buffer for that layer's input
    def __init__(self, model, *, lossy: LossyConfig | str | None = None, max_text_tokens: int = 200,
                 pdl: bool | None = None, attn_backend: str | None = None, attn_config=None):
        cfg = model.config
        self.model = model
        self.prefix = model.prefix_lm
        self.pooler = model.pooler
        self.expert = model.expert
        self.lossy = lossy if isinstance(lossy, LossyConfig) else LossyConfig.parse(lossy)
        dev = model.multi_modal_projector.weight.device
        self.device = dev
        if pdl is None:
            pdl = torch.cuda.get_device_capability(dev) >= (9, 0) and os.environ.get("PI05_PDL", "1") != "0"
        self.pdl = pdl
        # SigLIP layers on ops/vit_kernels (fused bias / residual / GELU / fp8 quantisation, tiles for 512 rows) instead
        # of vLLM's modules; timing and summation order only. Falls back to vLLM per call where it cannot match the
        # module forward (fake-quant activation hooks on the SigLIP MLPs).
        self.vit_triton = os.environ.get("PI05_VIT_TRITON", "0") == "1"
        # The prefix's bf16 qkv / o projections (PI05_PREFIX_TRITON) and its fp8 MLP GEMMs (PI05_PREFIX_TRITON_FP8, the
        # same E4M3 operands and scales) on ops/vit_kernels' GEMM instead of cuBLAS / CUTLASS; summation order only.
        self.prefix_triton = os.environ.get("PI05_PREFIX_TRITON", "0") == "1"
        self.prefix_triton_fp8 = os.environ.get("PI05_PREFIX_TRITON_FP8", "0") == "1"
        # SigLIP attention on ops/vit_kernels.vit_attention (one pass over the 256 keys of an image) instead of
        # FlashAttention-2 on the Triton SigLIP path; rounding points as FA2's, block-wise rescaling aside.
        self.vit_attn = os.environ.get("PI05_VIT_ATTN", "0") == "1"
        # SigLIP's fp8 MLP with fc1's N and fc2's K zero-padded 4304 -> 4352, so fc2 has no masked K tail (job a16:
        # 21.0 -> 15.4 us per fc2, 0.12 ms per call). The padded columns are exact zeros (GELU(0) = 0, zero codes) and
        # the K order is unchanged: bit-exact. Per-token fp8 path only (not kernels=group, not vitpar). Off by default.
        self.vit_fc2_pad = os.environ.get("PI05_VIT_FC2_PAD", "0") == "1"
        if (self.vit_triton or self.prefix_triton or self.prefix_triton_fp8) and os.environ.get("PI05_TUNED_VIT"):
            from pi05_vllm.ops.vit_kernels import load_tuned_vit

            load_tuned_vit(os.environ["PI05_TUNED_VIT"])
        self._vit_cus: dict[tuple[int, int], torch.Tensor] = {}  # (images, tokens per image) -> cu_seqlens
        self.num_images = cfg.num_images
        self.image_size = size = cfg.vision_config.image_size
        self.patch_size = ps = cfg.vision_config.patch_size
        self.grid = grid = size // ps
        if grid * grid != cfg.num_image_tokens:
            raise ValueError(f"{cfg.num_image_tokens} image tokens per camera is not a {grid}x{grid} patch grid")
        # img_tokens: image tokens of the full model (text positions start there); n_img: those entering the prefix.
        self.img_tokens = cfg.num_images * cfg.num_image_tokens
        self.patch_rows = r0, r1 = self.lossy.patch_rows(grid)
        # Patch selection before SigLIP (patches=stride:K | contrast:K): K of the content patches per camera.
        self.patch_sel = self.lossy.patch_selector(grid)
        self.patches_per_camera = ppc = self.patch_sel[1] if self.patch_sel else (r1 - r0) * grid
        self.n_enc = self.num_images * ppc  # image tokens out of SigLIP
        # merge=vit:K: SigLIP averages its residual stream over 2x2 patches before layer K, so pool2's 128 tokens
        # leave SigLIP directly (lossy.py checks tokens=pool2, patches=all, no compressor).
        self.merge_at = self.lossy.merge_layer
        if self.merge_at is not None:
            n_vit = cfg.vision_config.num_hidden_layers
            if self.merge_at >= n_vit or grid % 2:
                raise ValueError(f"merge=vit:{self.merge_at} needs a SigLIP layer index below {n_vit} and an even "
                                 f"patch grid (this model: {n_vit} layers, {grid}x{grid} patches)")
            self.n_enc //= 4
        # vitdrop=A:B: SigLIP layers A..B-1 do not run (lossy.py checks patches=all, no merge)
        self.vit_drop = self.lossy.vit_dropped
        if self.vit_drop and max(self.vit_drop) >= cfg.vision_config.num_hidden_layers - 1:
            raise ValueError(f"vitdrop={self.lossy.vitdrop}: this model's SigLIP has "
                             f"{cfg.vision_config.num_hidden_layers} layers (the last one always runs)")
        # vitpar=A:K: SigLIP layers from A on in groups of K side by side (_vit_group); their weights stacked per group,
        # copied on the first (uncaptured) run, when this lane's weights are the active ones.
        self.vit_par = self.lossy.vit_par
        self._vit_stacks: dict[int, dict] = {}
        self._vit_pads: dict[tuple, tuple] = {}  # PI05_VIT_FC2_PAD: per SigLIP layer, its padded fc1 / fc2 operands
        self.n_img = self.lossy.num_image_tokens(ppc, self.num_images, grid)
        self.random_tokens = self.lossy.tokens.startswith("random:")
        # Selectors (token_select): static index lists (stride, pool2) or a per-call greedy pass in the graph.
        self.selector = None
        if token_select.SPEC.fullmatch(self.lossy.tokens):
            self.selector, sel_n, sel_share = token_select.parse(self.lossy.tokens)
            self.sel_quotas = (None if sel_n is None else
                               token_select.quotas(sel_n, sel_share, self.num_images, ppc))
        self.horizon, self.action_dim = cfg.action_horizon, cfg.action_dim
        # Trained add-ons (pi05_vllm/addons.py): a sampler head brings its own K-pass grid and noise scale (self.schedule
        # is what capture() selects) and runs in fp32 as trained (head_dtype=bf16: bf16 parameters); a token compressor refines pool2's 2x2 means or
        # (tokens=learned) maps all patches to its layout's cells, with bf16 parameters (fp32 ones cost 1.3-1.7 ms).
        self.schedule = self.lossy.schedule
        self.head = self.compressor = self.hidden_buf = None
        self.head_noise = 1.0
        if self.lossy.head != "none":
            from pi05_vllm.addons import load_head

            self.head, self.schedule, self.head_noise = load_head(self.lossy.head, dev)
            if self.lossy.head_dtype == "bf16":
                self.head.cast_params_(torch.bfloat16)
            hc = self.head.config
            if (hc["width"], hc["horizon"], hc["action_dim"]) != (self.expert.width, self.horizon, self.action_dim):
                raise ValueError(f"head={self.lossy.head}: trained for {hc}, not this model")
            self.hidden_buf = torch.zeros(self.horizon, self.expert.width, dtype=self.expert.ada_table.dtype,
                                          device=dev)
        if self.lossy.compress != "none":
            from pi05_vllm.addons import load_compressor

            self.compressor = load_compressor(self.lossy.compress, dev).cast_params_(torch.bfloat16)
            cc = self.compressor.config
            if self.lossy.tokens == "learned":
                want = dict(rows=(0, grid), grid=grid, cams=self.num_images, positions="topleft", size_bias=False)
                bad = cc.get("layout") is None
            else:
                want = dict(rows=tuple(self.patch_rows), pool=(2, 2), grid=grid, cams=self.num_images,
                            positions="topleft", size_bias=False)
                bad = cc.get("layout") is not None
            got = {k: tuple(cc[k]) if k in ("rows", "pool") else cc[k] for k in want}
            if bad or got != want or self.patch_sel is not None or self.compressor.k * self.num_images != self.n_img:
                raise ValueError(f"compress={self.lossy.compress}: {cc} does not fit tokens={self.lossy.tokens} "
                                 f"on this lane ({want}, {self.n_img} image tokens)")
        text = cfg.text_config
        self.num_heads, self.head_dim, self.eps = text.num_attention_heads, text.head_dim, text.rms_norm_eps
        self.max_text = _round_up(max_text_tokens, TEXT_BUCKET_STEP)
        self.max_tokens = self.n_img + self.max_text
        if self.max_tokens + self.horizon > model.num_slots or self.img_tokens + self.max_text > model.num_slots:
            raise ValueError(f"{self.max_tokens} prefix tokens + horizon exceed the K/V stash ({model.num_slots})")
        self.stash_key = model.stash_key
        # GemmaRMSNorm multiplies by the fp32 weight (1 + w); precompute it once per norm.
        self.w32 = []
        for layer in self.prefix.layers:
            pre = (layer.input_layernorm.weight.detach().float() + 1.0).contiguous()
            post = None if layer.kv_only else (layer.post_attention_layernorm.weight.detach().float() + 1.0).contiguous()
            self.w32.append((pre, post))

        # One pinned staging buffer -> one H2D copy per call: pixels | ids | (slot_len, pos_len) | sel | noise.
        n_pix = self.num_images * size * size * 3
        n_sel = self.n_img if self.random_tokens else 0
        self.off_ids = _round_up(n_pix, 16)
        self.off_len = self.off_ids + 8 * self.max_text
        self.off_sel = self.off_len + 16
        self.off_noise = self.off_sel + _round_up(8 * n_sel, 16)
        n_in = self.off_noise + 4 * self.horizon * self.action_dim
        self.h_in = torch.zeros(n_in, dtype=torch.uint8, pin_memory=True)
        self.d_in = torch.zeros(n_in, dtype=torch.uint8, device=dev)
        d = self.d_in
        self.pixels = d[:n_pix].view(self.num_images, size, size, 3)
        self.text_ids = d[self.off_ids : self.off_len].view(torch.int64)
        self.slot_len = d[self.off_len : self.off_len + 4].view(torch.int32)  # P' = n_img + T
        self.pos_len = d[self.off_len + 4 : self.off_len + 8].view(torch.int32)  # P = img_tokens + T
        self.sel = d[self.off_sel : self.off_sel + 8 * n_sel].view(torch.int64)  # random:N token indices (sorted)
        self.noise = d[self.off_noise :].view(torch.float32).view(self.horizon, self.action_dim)
        self.noise_gvec = None  # lever noisekeep=D: per-dimension start scale (G, with 1 at D)
        if self.lossy.noisekeep != "none":
            if int(self.lossy.noisekeep) >= self.action_dim:
                raise ValueError(f"noisekeep={self.lossy.noisekeep}: the model has {self.action_dim} action dimensions")
            self.noise_gvec = torch.full((self.action_dim,), self.lossy.noise_scale, dtype=torch.float32, device=dev)
            self.noise_gvec[int(self.lossy.noisekeep)] = 1.0
        hn = self.h_in.numpy()
        self.np_pixels = hn[:n_pix].reshape(self.num_images, size, size, 3)
        self.np_ids = hn[self.off_ids : self.off_len].view(np.int64)
        self.np_len = hn[self.off_len : self.off_len + 8].view(np.int32)
        self.np_sel = hn[self.off_sel : self.off_sel + 8 * n_sel].view(np.int64)
        self.np_noise = hn[self.off_noise :].view(np.float32).reshape(self.horizon, self.action_dim)
        self.h_out = torch.zeros(self.horizon, self.action_dim, dtype=torch.float32, pin_memory=True)
        self.np_out = self.h_out.numpy()

        # RoPE positions of the prefix rows: kept image tokens keep 256 * camera + patch, text j sits at 512 + j.
        if self.patch_sel is None:
            enc_pos = np.concatenate([c * grid * grid + np.arange(r0 * grid, r1 * grid) for c in range(self.num_images)])
        else:  # indices into each camera's content patches (contrast: rewritten in the graph with enc_pos)
            kind, k = self.patch_sel
            kept = token_select.stride_indices(r1 - r0, grid, k) if kind == "stride" else list(range(k))
            enc_pos = np.concatenate([c * grid * grid + r0 * grid + np.asarray(kept) for c in range(self.num_images)])
            self.patch_idx = torch.tensor([kept] * self.num_images, dtype=torch.long, device=dev)
            self._cam_off = torch.arange(self.num_images, device=dev)[:, None] * (grid * grid) + r0 * grid
        pos = np.empty(self.max_tokens, dtype=np.int64)
        pos[: self.n_img] = enc_pos[: self.n_img]  # all / camera0 (random, coverage: rewritten in the graph)
        if self.lossy.tokens == "learned":  # the cells' top-left patches
            pos[: self.n_img] = self.compressor.positions.cpu().numpy().astype(np.int64)
        if self.selector in ("stride", "pool2"):
            static = token_select.static_selection(self.selector, None if self.selector == "pool2" else self.n_img,
                                                   int(token_select.parse(self.lossy.tokens)[2]), self.num_images,
                                                   r1 - r0, grid)
            if len(static) != self.n_img:
                raise ValueError(f"{self.lossy.tokens}: {len(static)} static tokens, expected {self.n_img}")
            pos[: self.n_img] = enc_pos[static]
            self.static_sel = torch.tensor(static, dtype=torch.long, device=dev)
        elif self.selector == "coverage":
            self.cov_kernel = (token_select.spatial_kernel(r1 - r0, grid, token_select.COVERAGE_SIGMA, dev)
                               if self.patch_sel is None else None)  # else: from the kept patches, per call
        pos[self.n_img :] = self.img_tokens + np.arange(self.max_text)
        self.positions = torch.from_numpy(pos).to(dev)
        self.enc_pos = torch.from_numpy(enc_pos).to(dev)
        self.sel_rng = np.random.default_rng()
        if (r0, r1) != (0, grid):
            # Letterbox: SigLIP sees only patch rows [r0, r1). fp32 patch-embedding weights precomputed once (the
            # full path converts them on every call); the dropped pixel rows must be padding (zeros) on every call.
            emb = model.vision_tower.vision_model.embeddings
            self._pe_w32 = emb.patch_embedding.weight.detach().float().contiguous()
            self._pe_b32 = emb.patch_embedding.bias.detach().float().contiguous()
            self._pos32 = emb.position_embedding.weight.detach().float()[r0 * grid : r1 * grid].contiguous()
            self._vision_dtype = emb.patch_embedding.weight.dtype
            if (size * 3) % 8:
                raise ValueError("the letterbox padding check reads whole 8-byte words per pixel row")
            words = hn[:n_pix].view(np.uint64).reshape(self.num_images, -1)
            row_words = size * 3 // 8
            self._pad_words = [w for k in range(self.num_images)
                               for w in (words[k, : r0 * ps * row_words], words[k, r1 * ps * row_words :])]
            kw = dict(max_text_tokens=max_text_tokens, pdl=pdl, attn_backend=attn_backend, attn_config=attn_config)
            # A compressor trained on the letterbox rows does not fit the full grid: the fallback pools without it.
            fb = dataclasses.replace(self.lossy, patches="all", compress="none")
            self.fallback: Pi05FastPath | None = Pi05FastPath(model, lossy=fb, **kw)
        else:
            self.fallback = None
        self.fallback_calls = 0
        attn_backend = attn_backend or os.environ.get("PI05_FAST_ATTN", "fa2")
        if self.lossy.prop_prefix:  # FA2 takes no per-key bias
            attn_backend = "triton"
        if self.lossy.prop_expert and not isinstance(self.expert.attn, TritonExpertAttention):
            raise ValueError("prop=expert|both needs the Triton expert attention (unset PI05_EXPERT_ATTN=fa2)")
        balanced = False
        if attn_backend == "triton" and attn_config is None and os.environ.get("PI05_TUNED_VIT"):
            # bench/tune_vit.py --extra prefix_attn: {"prefix_attn": {"config": [...], "balanced": bool}}
            tuned = json.loads(pathlib.Path(os.environ["PI05_TUNED_VIT"]).read_text()).get("prefix_attn")
            if tuned:
                from pi05_vllm.ops.expert_attn import AttnConfig

                attn_config, balanced = AttnConfig(*tuned["config"]), bool(tuned.get("balanced", False))
        self.attn = PrefixAttention(
            max_tokens=self.max_tokens, num_heads=self.num_heads, head_dim=self.head_dim, device=dev,
            backend=attn_backend, fa_settings=vllm_encoder_attn_settings(self.prefix.layers[0].self_attn.attn),
            config=attn_config or DEFAULT_PREFIX_ATTN_CONFIG, pdl=pdl, balanced=balanced,
            key_bias=(self.n_img, PROP_BIAS) if self.lossy.prop_prefix else None,
        )
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._denoise_graph: torch.cuda.CUDAGraph | None = None  # infer_many: denoise only, any prompt length
        self.pool = None
        # time_gpu: also time H2D copy -> graph -> D2H copy with events (last_gpu_ms; costs a few us of host time).
        self.time_gpu = False
        self.last_gpu_ms = float("nan")
        self.ev_start = torch.cuda.Event(enable_timing=True)
        self.ev_end = torch.cuda.Event(enable_timing=True)
        self.done = torch.cuda.Event()  # no timing: cheapest to record and query
        self.rng = np.random.default_rng()
        # Per-stage graphs (profiling only): stage boundaries go through this static buffer.
        self._h_static: torch.Tensor | None = None

    # ------------------------------------------------------------------------------------- construction
    @classmethod
    def from_llm(cls, llm, **kw) -> "Pi05FastPath":
        """Build inside the in-process worker (VLLM_ENABLE_V1_MULTIPROCESSING=0, as make_llm sets)."""
        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") != "0":
            raise RuntimeError("the fast path needs the in-process engine (VLLM_ENABLE_V1_MULTIPROCESSING=0)")

        def build(model):
            if not hasattr(model, "_pi05_fastpaths"):
                model._pi05_fastpaths = []
            model._pi05_fastpaths.append(cls(model, **kw))
            return model._pi05_fastpaths[-1]

        fp = llm.apply_model(build)[0]
        if not isinstance(fp, cls) or llm.apply_model(lambda m: id(m._pi05_fastpaths[-1]))[0] != id(fp):
            raise RuntimeError("apply_model returned a copy: the engine is not in-process")
        return fp

    @property
    def stash(self) -> torch.Tensor:
        """The K/V stash [layers, num_slots, 2 * head_dim] that rope_stash writes."""
        return get_stash(self.stash_key)

    # ------------------------------------------------------------------------------------- graph body
    def bucket(self, num_text_tokens: int) -> int:
        tb = _round_up(max(num_text_tokens, 1), TEXT_BUCKET_STEP)
        if tb > self.max_text:
            raise ValueError(f"prompt of {num_text_tokens} tokens exceeds max_text_tokens={self.max_text}")
        return tb

    def _rows_embed(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pi05SiglipEmbeddings restricted to patch rows [r0, r1) (and a patch selector's kept patches), fp32 patch
        embedding plus position embedding: [N, S, D] in SigLIP's dtype."""
        ps, (r0, r1) = self.patch_size, self.patch_rows
        x = pixels[:, r0 * ps : r1 * ps].permute(0, 3, 1, 2).float()
        x = x / 255.0 * 2.0 - 1.0
        feats = F.conv2d(x, self._pe_w32, self._pe_b32, stride=ps)
        feats = feats.flatten(2).transpose(1, 2) + self._pos32
        if self.patch_sel is not None:
            if self.patch_sel[0] == "contrast":
                self.patch_idx.copy_(token_select.patch_contrast_topk(pixels, self.patch_rows, ps, self.patch_sel[1]))
                self.enc_pos.copy_((self._cam_off + self.patch_idx).reshape(-1))
            feats = feats.gather(1, self.patch_idx[..., None].expand(-1, -1, feats.shape[-1]))
        return feats.to(self._vision_dtype)

    def _encode_rows(self, pixels: torch.Tensor) -> torch.Tensor:
        """Model._encode_images restricted to patch rows [r0, r1) on vLLM's SigLIP modules: [N, S, 2048], not scaled."""
        vm = self.model.vision_tower.vision_model
        h = vm.encoder(inputs_embeds=self._rows_embed(pixels), return_all_hidden_states=False)
        return self.model.multi_modal_projector(vm.maybe_layer_norm_and_apply_head(h))

    def _vit_cu(self, n_img: int, seq: int) -> torch.Tensor:
        """cu_seqlens of n_img images of seq tokens, made once (the first, uncaptured call) and kept."""
        key = (n_img, seq)
        if key not in self._vit_cus:
            self._vit_cus[key] = torch.arange(0, (n_img + 1) * seq, seq, dtype=torch.int32, device=self.device)
        return self._vit_cus[key]

    def _encode_merged(self, pixels: torch.Tensor) -> torch.Tensor:
        """model._encode_images with merge=vit:K, vitdrop=A:B or vitpar=A:K on vLLM's SigLIP modules (fake-quant hooks
        see every layer that runs): [N, 64 or 256, 2048], not scaled."""
        vm = self.model.vision_tower.vision_model
        x = pixels.to(device=self.device, non_blocking=True).permute(0, 3, 1, 2).float()
        x = x / 255.0 * 2.0 - 1.0  # as model._encode_images
        h = vm.embeddings(x)  # [N, 256, D]
        n, seq, d = h.shape
        for group in vit_layer_groups(len(vm.encoder.layers), self.vit_par):
            li, layer = group[0], vm.encoder.layers[group[0]]
            if li in self.vit_drop:
                continue
            if len(group) > 1:
                hf = h.float()
                h = (hf + sum(vm.encoder.layers[j](h)[0].float() - hf for j in group)).to(h.dtype)
                continue
            if li == self.merge_at:
                h = pool2x2_rows(h.reshape(n * seq, d), n, seq).view(n, seq // 4, d)
                seq //= 4
            h, _ = layer(h)
        return self.model.multi_modal_projector(vm.maybe_layer_norm_and_apply_head(h))

    def _embed(self, tb: int) -> torch.Tensor:
        if self.patch_rows == (0, self.grid):
            img = self._vit_triton(self.pixels) if self.vit_triton else None
            if img is None and self.lossy.kernels == "group":
                raise RuntimeError("kernels=group needs the Triton SigLIP path (PI05_VIT_TRITON=1 and fp8 MLP kernels)")
            if img is None and (self.merge_at is not None or self.vit_drop or self.vit_par):
                img = self._encode_merged(self.pixels)
            if img is None:
                img = self.model._encode_images(self.pixels)  # the vLLM path's own encoder call
        else:
            if self.lossy.kernels == "group":
                raise RuntimeError("kernels=group needs the full patch grid on the Triton SigLIP path")
            img = self._vit_triton(self.pixels, content_rows=True) if self.vit_triton and self.patch_sel is None else None
            if img is None:
                img = self._encode_rows(self.pixels)
        img = img.reshape(self.n_enc, -1)  # [n_enc, 2048], not scaled
        if self.patch_sel is not None and self.patch_sel[0] == "contrast" and self.lossy.tokens in ("all", "camera0"):
            self.positions[: self.n_img].copy_(self.enc_pos[: self.n_img])  # this call's patches
        if self.lossy.tokens == "camera0":
            img = img[: self.patches_per_camera]
        elif self.random_tokens:
            img = img.index_select(0, self.sel)
            torch.index_select(self.enc_pos, 0, self.sel, out=self.positions[: self.n_img])
        elif self.compressor is not None:  # pool2 refinement or tokens=learned
            rows = self.compressor(img.view(1, self.num_images, self.patches_per_camera, -1))[0]
            img = rows[0].to(img.dtype)
        elif self.selector == "pool2" and self.merge_at is None:
            img = token_select.pool2(img, self.num_images, self.patches_per_camera // self.grid, self.grid)
        elif self.selector == "stride":
            img = img.index_select(0, self.static_sel)
        elif self.selector == "coverage":
            kernel = self.cov_kernel
            if kernel is None:  # [cams, K, K] over the kept patches' (row, col)
                rc = torch.stack([self.patch_idx // self.grid, self.patch_idx % self.grid], dim=-1)
                kernel = token_select.spatial_kernel_at(rc, token_select.COVERAGE_SIGMA)
            sel = token_select.coverage_select(img, self.num_images, self.patches_per_camera, self.sel_quotas, kernel)
            img = img.index_select(0, sel)
            torch.index_select(self.enc_pos, 0, sel, out=self.positions[: self.n_img])
        txt = self.prefix.embed_input_ids(self.text_ids[:tb])  # embed_tokens(ids) * normalizer
        return torch.cat([img, txt], dim=0)

    def _vit_mlp_kinds(self, layers) -> list[tuple[object, object, object]] | None:
        """Per layer (qkv, fc1, fc2): an fp8 op (E4M3 codes, row scales; fp8_token activations) while a kernel lane
        captures, "bf16" for a module without kernel and without activation hook, or None if some module has a
        fake-quant hook."""
        from pi05_vllm.ops.quant_linear import VllmFp8Op

        kinds = []
        for layer in layers:
            pair = []
            for mod in (layer.self_attn.qkv_proj, layer.mlp.fc1, layer.mlp.fc2):
                op = getattr(mod, "_pi05_kernel", None)
                if isinstance(op, VllmFp8Op):
                    pair.append(op)
                elif op is None and not mod._forward_pre_hooks:
                    pair.append("bf16")
                else:
                    return None
            kinds.append(tuple(pair))
        return kinds

    def _vit_stack(self, step: list[int], layers, kinds) -> dict:
        """The operands of a vitpar group's layers, stacked [K, ...] for ops/vit_kernels' *_par kernels."""
        st = self._vit_stacks.get(step[0])
        if st is not None:
            return st
        ls, ks = [layers[i] for i in step], [kinds[i] for i in step]

        def stack(ts) -> torch.Tensor:
            return torch.stack([t.detach() for t in ts]).contiguous()

        def linear(name: str, mods, ops) -> dict:
            fp8 = [op != "bf16" for op in ops]
            if any(fp8) != all(fp8):
                raise ValueError(f"vitpar={self.lossy.vitpar}: SigLIP layers {step} mix bf16 and fp8 {name}")
            out = {"fp8": all(fp8), "bias": stack([m.bias for m in mods])}
            out["w"] = stack([op.w_t.t() for op in ops] if out["fp8"] else [m.weight for m in mods])
            out["ws"] = stack([op.ws.view(-1) for op in ops]) if out["fp8"] else None
            return out

        st = {"eps": (ls[0].layer_norm1.eps, ls[0].layer_norm2.eps), "scale": ls[0].self_attn.scale,
              "qkv": linear("qkv", [x.self_attn.qkv_proj for x in ls], [k[0] for k in ks]),
              "o": linear("o", [x.self_attn.out_proj for x in ls], ["bf16"] * len(ls)),
              "fc1": linear("fc1", [x.mlp.fc1 for x in ls], [k[1] for k in ks]),
              "fc2": linear("fc2", [x.mlp.fc2 for x in ls], [k[2] for k in ks])}
        for i in (1, 2):
            norms = [getattr(x, f"layer_norm{i}") for x in ls]
            st[f"ln{i}"] = (stack([m.weight for m in norms]), stack([m.bias for m in norms]))
        self._vit_stacks[step[0]] = st
        return st

    def _vit_padded(self, k1, k2, mlp) -> tuple:
        """(fc1 codes [P, D], fc1 scales [P], fc1 bias [P], fc2 codes [D, P]) with P = vit_kernels.FC2_PAD: fc1's extra
        rows and fc2's extra columns are zeros (scales 1), built once per layer outside graph capture."""
        from pi05_vllm.ops import vit_kernels as vk

        key = (k1.w_t.data_ptr(), k2.w_t.data_ptr())
        pad = self._vit_pads.get(key)
        if pad is not None:
            return pad
        assert not torch.cuda.is_current_stream_capturing(), "PI05_VIT_FC2_PAD operands are built in the warm-up runs"
        w1, w2 = k1.w_t.t(), k2.w_t.t()  # [I, D], [D, I] E4M3
        i, d = w1.shape
        p = vk.FC2_PAD
        assert w2.shape == (d, i) and i <= p, (w1.shape, w2.shape)
        w1p = torch.zeros(p, d, dtype=w1.dtype, device=w1.device)
        w1p[:i].copy_(w1)
        ws1 = torch.ones(p, dtype=torch.float32, device=w1.device)
        ws1[:i].copy_(k1.ws.view(-1))
        b1 = torch.zeros(p, dtype=mlp.fc1.bias.dtype, device=w1.device)
        b1[:i].copy_(mlp.fc1.bias.detach())
        w2p = torch.zeros(d, p, dtype=w2.dtype, device=w2.device)
        w2p[:, :i].copy_(w2)
        pad = self._vit_pads[key] = (w1p, ws1, b1, w2p)
        return pad

    def _vit_group(self, h: torch.Tensor, st: dict, n_img: int, seq: int, heads: int, hd: int,
                   xs: torch.Tensor | None = None) -> None:
        """K SigLIP layers side by side on the residual stream h [rows, D], updated in place: h + sum_j (layer_j(x_j) -
        x_j), with x_j = h or the layers' own inputs xs [K * rows, D]. One kernel per step for all K layers (9 in all;
        each layer's rounding points are those of the one-layer path)."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        from pi05_vllm.ops import vit_kernels as vk

        rows, d = h.shape
        k = st["ln1"][0].shape[0]
        x = h if xs is None else xs

        def linear(name: str, src: torch.Tensor, **kw) -> torch.Tensor:  # src: bf16 rows of every layer
            op = st[name]
            if not op["fp8"]:
                return vk.vit_gemm_par(src, op["w"], bias=op["bias"], **kw)
            q, s = vk.token_quant(src) if isinstance(src, torch.Tensor) else src
            return vk.vit_gemm_par(q, op["w"], a_scale=s, w_scale=op["ws"], bias=op["bias"], **kw)

        qkv = linear("qkv", vk.layer_norm_par(x, *st["ln1"], st["eps"][0], m=rows, quant=st["qkv"]["fp8"]))
        if self.vit_attn and seq & (seq - 1) == 0:
            attn = vk.vit_attention(qkv, k * n_img, seq, heads, hd, st["scale"])
        else:
            attn = torch.empty(k * rows, heads, hd, dtype=torch.bfloat16, device=self.device)
            q, kk, v = (qkv[:, i * d:(i + 1) * d].view(k * rows, heads, hd) for i in range(3))
            cu = self._vit_cu(k * n_img, seq)
            flash_attn_varlen_func(q, kk, v, max_seqlen_q=seq, cu_seqlens_q=cu, max_seqlen_k=seq, cu_seqlens_k=cu,
                                   softmax_scale=st["scale"], causal=False, out=attn, fa_version=2)
            attn = attn.view(k * rows, d)
        u = linear("o", attn, residual=x)
        mid = linear("fc1", vk.layer_norm_par(u, *st["ln2"], st["eps"][1], m=rows, quant=st["fc1"]["fp8"]), gelu=True)
        vk.par_sum_(h, linear("fc2", mid, residual=u), xs)

    def _vit_triton(self, pixels: torch.Tensor, content_rows: bool = False) -> torch.Tensor | None:
        """model._encode_images with the SigLIP layers, post-norm and projector on ops/vit_kernels (8 kernels per layer;
        vLLM's patch and position embedding). content_rows: the letterbox patch rows only (_rows_embed; 2026-12-16, before
        that letterbox ran on vLLM's modules); attention then runs on FA2 when the per-image length is not a power
        of two (vit_attention's tiles). None: this lane needs vLLM's modules (fake-quant hooks)."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        from pi05_vllm.ops import vit_kernels as vk

        vm = self.model.vision_tower.vision_model
        kinds = self._vit_mlp_kinds(vm.encoder.layers)
        if kinds is None or getattr(vm, "head", None) is not None:
            return None
        if content_rows:
            emb = self._rows_embed(pixels)  # [N, S, D]: S = 160 content patches per image under letterbox
        else:
            x = pixels.to(device=self.device, non_blocking=True).permute(0, 3, 1, 2).float()
            x = x / 255.0 * 2.0 - 1.0  # as model._encode_images
            emb = vm.embeddings(x)  # [N, S, D] bf16
        n_img, seq, d = emb.shape
        rows = n_img * seq
        h = emb.reshape(rows, d).contiguous()  # the residual stream, updated in place
        heads = vm.config.num_attention_heads
        hd = d // heads
        cu = self._vit_cu(n_img, seq)
        attn_out = torch.empty(rows, heads, hd, dtype=torch.bfloat16, device=self.device)
        group = self.lossy.kernels == "group"
        for step in vit_layer_groups(len(kinds), self.vit_par):
            li, layer, (kq, k1, k2) = step[0], vm.encoder.layers[step[0]], kinds[step[0]]
            if len(step) > 1:  # vitpar=A:K
                self._vit_group(h, self._vit_stack(step, vm.encoder.layers, kinds), n_img, seq, heads, hd)
                continue
            if li in self.vit_drop:  # vitdrop=A:B
                continue
            if li == self.merge_at:  # merge=vit:K: 2x2 means of the residual stream (fp32), 64 tokens per image
                h = pool2x2_rows(h, n_img, seq)
                seq //= 4
                rows = n_img * seq
                cu = self._vit_cu(n_img, seq)
                attn_out = torch.empty(rows, heads, hd, dtype=torch.bfloat16, device=self.device)
            ln1, ln2, sa, mlp = layer.layer_norm1, layer.layer_norm2, layer.self_attn, layer.mlp
            if kq == "bf16":
                qkv = vk.vit_gemm(vk.layer_norm(h, ln1.weight, ln1.bias, ln1.eps), sa.qkv_proj.weight,
                                  bias=sa.qkv_proj.bias)
            else:  # W8A8 qkv (weights=q1v): LN1 emits per-token E4M3
                xq, xs = vk.layer_norm(h, ln1.weight, ln1.bias, ln1.eps, quant=True)
                qkv = vk.vit_gemm(xq, kq.w_t.t(), a_scale=xs, w_scale=kq.ws.view(-1), bias=sa.qkv_proj.bias)
            if self.vit_attn and seq & (seq - 1) == 0:
                vk.vit_attention(qkv, n_img, seq, heads, hd, sa.scale, out=attn_out.view(rows, d))
            else:
                q, k, v = (qkv[:, i * d:(i + 1) * d].view(rows, heads, hd) for i in range(3))
                flash_attn_varlen_func(q, k, v, max_seqlen_q=seq, cu_seqlens_q=cu, max_seqlen_k=seq,
                                       cu_seqlens_k=cu, softmax_scale=sa.scale, causal=False, out=attn_out,
                                       fa_version=2)
            vk.vit_gemm(attn_out.view(rows, d), sa.out_proj.weight, bias=sa.out_proj.bias, residual=h, out=h)
            if group:  # fc1 stores E4M3 codes with per-(token, 128 columns) scales; fc2 reads them: no token_quant
                assert k1 != "bf16" and k2 != "bf16", "kernels=group needs fp8 fc1 and fc2 kernels"
                xq, xs = vk.layer_norm(h, ln2.weight, ln2.bias, ln2.eps, quant=True)
                mq, ms = vk.vit_gemm(xq, k1.w_t.t(), a_scale=xs, w_scale=k1.ws.view(-1), bias=mlp.fc1.bias, gelu=True,
                                     quant_out=vk.GROUP)
                vk.vit_gemm(mq, k2.w_t.t(), a_scale=ms, w_scale=k2.ws.view(-1), bias=mlp.fc2.bias, residual=h, out=h,
                            a_group=vk.GROUP)
                continue
            if k1 == "bf16":
                mid = vk.vit_gemm(vk.layer_norm(h, ln2.weight, ln2.bias, ln2.eps), mlp.fc1.weight, bias=mlp.fc1.bias,
                                  gelu=True)
            elif self.vit_fc2_pad and k2 != "bf16":  # PI05_VIT_FC2_PAD: the MLP on zero-padded operands
                w1p, ws1, b1, w2p = self._vit_padded(k1, k2, mlp)
                xq, xs = vk.layer_norm(h, ln2.weight, ln2.bias, ln2.eps, quant=True)
                mq, ms = vk.token_quant(vk.vit_gemm(xq, w1p, a_scale=xs, w_scale=ws1, bias=b1, gelu=True))
                vk.vit_gemm(mq, w2p, a_scale=ms, w_scale=k2.ws.view(-1), bias=mlp.fc2.bias, residual=h, out=h)
                continue
            else:
                xq, xs = vk.layer_norm(h, ln2.weight, ln2.bias, ln2.eps, quant=True)
                mid = vk.vit_gemm(xq, k1.w_t.t(), a_scale=xs, w_scale=k1.ws.view(-1), bias=mlp.fc1.bias, gelu=True)
            if k2 == "bf16":
                vk.vit_gemm(mid, mlp.fc2.weight, bias=mlp.fc2.bias, residual=h, out=h)
            else:
                mq, ms = vk.token_quant(mid)
                vk.vit_gemm(mq, k2.w_t.t(), a_scale=ms, w_scale=k2.ws.view(-1), bias=mlp.fc2.bias, residual=h, out=h)
        post, proj = vm.post_layernorm, self.model.multi_modal_projector
        feats = vk.layer_norm(h, post.weight, post.bias, post.eps)
        return vk.vit_gemm(feats, proj.weight, bias=proj.bias).view(n_img, seq, -1)

    def _prefix_layers(self, h: torch.Tensor, tb: int) -> None:
        """The 18 Gemma layers over [P_b, 2048]; leaves every layer's K/V in the stash."""
        positions = self.positions[: self.n_img + tb]
        cos, sin = self.prefix.rope_cos, self.prefix.rope_sin
        self.attn.set_prefix_len(self.slot_len)
        stash = get_stash(self.stash_key)  # the tensor rope_stash writes (load_weights may re-register it)
        residual = None
        pdl = self.pdl
        kv_only = self.lossy.kv_only_layers(len(self.prefix.layers))  # depth=skip:N | kv:A.B.C and the last layer
        pending = True  # h still has to be added to the residual stream (not after a K/V-only layer)
        # freeze=img:L: from layer L on, the image rows [0, n_img) only project K/V (their residual rows stay as layer
        # L-1 left them); attention queries, o_proj and the MLP run on the text rows [n_img, P) only.
        fl = self.lossy.freeze_layer
        nf = self.n_img if fl is not None else 0
        if fl is not None and fl >= min(kv_only):
            raise ValueError(f"freeze={self.lossy.freeze} with depth={self.lossy.depth}: layer {fl} is not a full layer")
        for i, layer in enumerate(self.prefix.layers):
            pre, post = self.w32[i]
            attn = layer.self_attn
            qkv_op = getattr(attn.qkv_proj, "_pi05_kernel", None)  # FP8 qkv (class prefix_qkv): the norm quantises
            q8 = getattr(qkv_op, "prequant", None) == "fp8_token" and not (nf and i > fl and pending)
            x = None
            if q8:
                first = residual is None
                residual = h if first else residual
                src, add = (h, None if first else residual) if pending else (residual, None)
                qkv = self._prefix_gemm_q(qkv_op, *add_rmsnorm_fp8(src, add, pre, self.eps, pdl=pdl))
            elif residual is None:
                residual = h  # updated in place from here on (the embeddings are not needed again)
                x = add_rmsnorm(h, None, pre, self.eps, pdl=pdl)
            elif nf and i > fl and pending:  # h holds the text rows only: the image rows are normed as they are
                x = torch.empty_like(residual)
                add_rmsnorm(h, residual[nf:], pre, self.eps, out=x[nf:], pdl=pdl)
                add_rmsnorm(residual[:nf], None, pre, self.eps, out=x[:nf], pdl=pdl)
            elif pending:
                x = add_rmsnorm(h, residual, pre, self.eps, pdl=pdl)
            else:  # after a K/V-only layer: the residual stream is as it was
                x = add_rmsnorm(residual, None, pre, self.eps, pdl=pdl)
            if self.record_h is not None and i in self.record_h:  # layer i's input (pi05_vllm/prepared.py)
                self.record_h[i].copy_(residual)
            if not q8:
                qkv = self._prefix_linear(attn.qkv_proj, x)
            q, _ = rope_stash(qkv, positions, cos, sin, self.stash_key, i, self.num_heads, self.head_dim, pdl=pdl)
            if layer.kv_only:
                break
            pending = i not in kv_only
            if not pending:
                continue
            res = residual
            if nf and i >= fl:  # the text rows go on alone; keys are still all P rows
                h = self._prefix_linear(attn.o_proj, self.attn(q[nf:], stash[i], self.slot_len, max_k=q.shape[0]))
                res = residual[nf:]
            else:
                h = self._prefix_linear(attn.o_proj, self.attn(q, stash[i], self.slot_len))
            mlp = layer.mlp
            # kernels=vllm with FP8 MLP ops installed (capture only): the producers emit the FP8 activations
            gu_op = getattr(mlp.gate_up_proj, "_pi05_kernel", None)
            dn_op = getattr(mlp.down_proj, "_pi05_kernel", None)
            if getattr(gu_op, "prequant", None) == "fp8_token":
                gu = self._prefix_gemm_q(gu_op, *add_rmsnorm_fp8(h, res, post, self.eps, pdl=pdl))
            else:
                gu = mlp.gate_up_proj(add_rmsnorm(h, res, post, self.eps, pdl=pdl))[0]
            if getattr(dn_op, "prequant", None) == "fp8_token":
                h = self._prefix_gemm_q(dn_op, *gelu_mul_fp8(gu, pdl=pdl))
            else:
                h = mlp.down_proj(gelu_mul(gu, pdl=pdl))[0]

    def _prefix_linear(self, mod, x: torch.Tensor) -> torch.Tensor:
        """A bias-free bf16 prefix projection: vLLM's linear (cuBLAS), or ops/vit_kernels' GEMM (PI05_PREFIX_TRITON)."""
        if self.prefix_triton and mod.bias is None and mod.weight.dtype == torch.bfloat16 and \
                type(mod.quant_method).__name__ == "UnquantizedLinearMethod":
            from pi05_vllm.ops.vit_kernels import vit_gemm

            return vit_gemm(x, mod.weight)
        return mod(x)[0]

    def _prefix_gemm_q(self, op, xq: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        """An fp8 MLP GEMM on producer-quantised activations: the op's own kernel, or ops/vit_kernels' GEMM on the same
        E4M3 codes and scales (PI05_PREFIX_TRITON_FP8)."""
        from pi05_vllm.ops.quant_linear import VllmFp8Op

        if self.prefix_triton_fp8 and isinstance(op, VllmFp8Op):
            from pi05_vllm.ops.vit_kernels import vit_gemm

            return vit_gemm(xq, op.w_t.t(), a_scale=xs.reshape(-1), w_scale=op.ws.view(-1))
        return op.gemm_q(xq, xs)

    def _denoise(self) -> None:
        # Reads the staging tensors in place (writes pooler.actions, static); the schedule is the one active at
        # capture (capture() and profile_stages() select self.schedule). lossy.noise != 1: the flow starts from
        # the staged noise times that scale (one elementwise kernel in the graph; infer_many replays it too).
        # head=...: the K passes start from the head's noise scale, the last one also writes its hidden state, and
        # the head's output replaces pooler.actions (it reads the unscaled staged noise, as in training).
        g = self.head_noise if self.head is not None else self.lossy.noise_scale
        noise = self.noise if g == 1.0 else self.noise * (self.noise_gvec if self.noise_gvec is not None else g)
        if self.head is None:
            self.pooler._run_loop(prefix_len=self.slot_len, noise=noise, position_offset=self.pos_len)
            return
        self.expert.hidden_out = self.hidden_buf
        try:
            self.pooler._run_loop(prefix_len=self.slot_len, noise=noise, position_offset=self.pos_len)
        finally:
            self.expert.hidden_out = None
        acts = self.pooler.actions
        acts.copy_(self.head(self.hidden_buf[None], acts[None], self.noise[None])[0])

    def _forward(self, tb: int) -> None:
        self._prefix_layers(self._embed(tb), tb)
        self._denoise()

    def _kernels(self):
        """lossy.kernels other than fake: the artifact's low-bit kernels routed in while graphs are captured (replays
        need nothing installed; the operands live in quant_apply's per-model cache)."""
        if self.lossy.kernels == "fake":
            return contextlib.nullcontext()
        from pi05_vllm.quant_apply import installed_kernels, kernel_ops

        provider = "best" if self.lossy.kernels == "group" else self.lossy.kernels  # group: best's ops, other scales
        return installed_kernels(self.model, kernel_ops(self.model, self.lossy.weights, provider))

    @contextlib.contextmanager
    def _expert_setup(self):
        """The shared expert as this lane runs it: its schedule, and the key bias of lever prop on the image slots."""
        with self.expert.using_schedule(self.schedule):
            if self.lossy.prop_expert:
                with self.expert.attn.using_key_bias(self.n_img, PROP_BIAS):
                    yield
            else:
                yield

    def _capture(self, body, warmup: int = 2) -> torch.cuda.CUDAGraph:
        with self._kernels():
            return self._capture_body(body, warmup)

    def _capture_body(self, body, warmup: int) -> torch.cuda.CUDAGraph:
        self.d_in.copy_(self.h_in)  # warm-up runs see the primed staging contents
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):  # Triton JIT, cuBLAS handles, allocator warm-up
                body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph(keep_graph=True)  # keep the cudaGraph_t for graph_node_counts()
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            body()
        g.instantiate()
        torch.cuda.synchronize()
        return g

    def _prime_staging(self, tb: int) -> None:
        """Valid dummy inputs for warm-up runs (P = full bucket, BOS ids, zero noise, the first N tokens)."""
        self.np_ids[:] = 2
        self.np_len[0] = self.n_img + tb
        self.np_len[1] = self.img_tokens + tb
        self.np_sel[:] = np.arange(len(self.np_sel))
        self.np_noise[:] = 0.0

    @torch.inference_mode()
    def capture(self, num_text_tokens: int | Sequence[int]) -> None:
        """Capture the graphs for these prompt lengths now (otherwise the first call of a bucket captures).
        The letterbox fallback (used only for frames whose dropped rows are not padding) captures lazily."""
        lengths = [num_text_tokens] if isinstance(num_text_tokens, int) else list(num_text_tokens)
        self._ensure_weights()
        with self._expert_setup():
            for tb in sorted({self.bucket(n) for n in lengths}):
                if tb not in self.graphs:
                    self._prime_staging(tb)
                    self.graphs[tb] = self._capture(lambda tb=tb: self._forward(tb))

    def _ensure_weights(self) -> None:
        from pi05_vllm.quant_apply import activate

        activate(self.model, self.lossy.weights)
        expert = self.model.expert
        if (expert.use_fused_epilogues or expert.splitk_rope) and expert._qkv_rope_w is None:
            expert.refresh_fused_weights()

    @torch.no_grad()
    def refresh_weight_caches(self) -> None:
        """Re-derive the cached copies of model weights in place (graphs keep their pointers): the fp32 norm gains and
        the letterbox path's fp32 patch embedding. quant_apply calls this after every weight swap."""
        for layer, (pre, post) in zip(self.prefix.layers, self.w32):
            pre.copy_(layer.input_layernorm.weight.detach().float() + 1.0)
            if post is not None:
                post.copy_(layer.post_attention_layernorm.weight.detach().float() + 1.0)
        if self.fallback is not None:
            emb = self.model.vision_tower.vision_model.embeddings
            r0, r1 = self.patch_rows
            self._pe_w32.copy_(emb.patch_embedding.weight.detach().float())
            self._pe_b32.copy_(emb.patch_embedding.bias.detach().float())
            self._pos32.copy_(emb.position_embedding.weight.detach().float()[r0 * self.grid : r1 * self.grid])
            self.fallback.refresh_weight_caches()

    def padding_has_content(self) -> bool:
        """Letterbox only: True if a dropped pixel row of the staged images is not zero padding."""
        return any(w.max() for w in self._pad_words)  # ~6 us for 4 x 28 KB

    # ------------------------------------------------------------------------------------- calls
    def infer(self, images_u8, token_ids: Sequence[int], noise: np.ndarray | None = None,
              seed: int | None = None, during=None) -> np.ndarray:
        """images_u8: [num_images, 224, 224, 3] uint8, or a sequence of [224, 224, 3] uint8 arrays (already
        resize_with_pad'ed); token_ids: the prompt (BOS ... "Action: "); noise [H, action_dim] fp32.
        during: CPU work to do while the GPU computes, called once (difference.py's change check).
        Returns normalized actions [H, action_dim] fp32."""
        st = self.model.__dict__.get("_pi05_weight_state")
        if (self.lossy.weights != "bf16" if st is None else st["active"] != self.lossy.weights):
            self._ensure_weights()
        t = len(token_ids)
        tb = self.bucket(t)
        if tb not in self.graphs:
            self.capture(t)
        if len(images_u8) != self.num_images:
            raise ValueError(f"expected {self.num_images} images, got {len(images_u8)}")
        for k in range(self.num_images):
            np.copyto(self.np_pixels[k], images_u8[k], casting="no")
        if self.fallback is not None and self.padding_has_content():
            self.fallback_calls += 1
            return self.fallback.infer(images_u8, token_ids, noise, seed, during)
        self.np_ids[:t] = token_ids
        self.np_ids[t:tb] = 0
        self.np_len[0] = self.n_img + t
        self.np_len[1] = self.img_tokens + t
        if self.random_tokens:
            rng = self.sel_rng if seed is None else np.random.default_rng((seed, 1))
            self.np_sel[:] = np.sort(rng.choice(self.n_enc, self.n_img, replace=False))
        if noise is not None:
            self.np_noise[:] = noise
        else:
            rng = self.rng if seed is None else np.random.default_rng(seed)
            self.np_noise[:] = rng.standard_normal((self.horizon, self.action_dim), dtype=np.float32)
        if self.time_gpu:
            self.ev_start.record()
        self.d_in.copy_(self.h_in, non_blocking=True)  # one H2D copy of the whole staging buffer
        self.graphs[tb].replay()
        self.h_out.copy_(self.pooler.actions, non_blocking=True)
        if self.time_gpu:
            self.ev_end.record()
        self.done.record()
        if during is not None:
            during()
        while not self.done.query():  # spin: a blocking wait can sleep the thread for ~100s of us
            pass
        if self.time_gpu:
            self.last_gpu_ms = self.ev_start.elapsed_time(self.ev_end)
        return self.np_out.copy()

    @torch.inference_mode()
    def infer_many(self, images_u8, token_ids: Sequence[int], noises: np.ndarray, seed: int | None = None) -> np.ndarray:
        """S action chunks for one observation, noises [S, H, action_dim] -> [S, H, action_dim] (normalized).

        The prefix is deterministic given the observation, so it runs once (the full graph, with noises[0]); the
        other samples replay only the denoise loop on the prefix K/V left in the stash. Bit-identical to S calls of
        infer() with the same noises, except for random:N token configs: one token draw per infer_many call, shared
        by its samples (infer() draws per call). Letterbox frames that need the fallback are delegated to it."""
        noises = np.ascontiguousarray(noises, dtype=np.float32)
        n = len(noises)
        out = np.empty((n, self.horizon, self.action_dim), dtype=np.float32)
        calls = self.fallback_calls
        out[0] = self.infer(images_u8, token_ids, noise=noises[0], seed=seed)
        if self.fallback_calls != calls:
            return self.fallback.infer_many(images_u8, token_ids, noises, seed)
        if n == 1:
            return out
        if self._denoise_graph is None:
            with self._expert_setup():
                self._denoise_graph = self._capture(self._denoise)  # warm-up re-runs this frame's denoise: harmless
        src = torch.from_numpy(noises[1:]).pin_memory().to(self.device, non_blocking=True)
        acts = torch.empty_like(src)
        for s in range(n - 1):
            self.noise.copy_(src[s])
            self._denoise_graph.replay()
            acts[s].copy_(self.pooler.actions)
        out[1:] = acts.cpu().numpy()
        return out

    # ------------------------------------------------------------------------------------- profiling
    @torch.inference_mode()
    def profile_stages(self, num_text_tokens: int, iters: int = 200) -> dict[str, float]:
        """GPU ms per stage from three separately captured graphs (vision+embed, prefix, denoise), plus the
        single fused graph. Uses the current staging contents (call infer() once first)."""
        self._ensure_weights()
        with self._expert_setup():
            return self._profile_stages(num_text_tokens, iters)

    def _profile_stages(self, num_text_tokens: int, iters: int) -> dict[str, float]:
        tb = self.bucket(num_text_tokens)
        if self._h_static is None:
            self._h_static = torch.zeros(self.max_tokens, self.prefix.config.hidden_size,
                                         dtype=torch.bfloat16, device=self.device)
        pb = self.n_img + tb
        hs = self._h_static[:pb]

        def stage_embed():
            hs.copy_(self._embed(tb))

        def stage_prefix():
            self._prefix_layers(hs.clone(), tb)  # the layer loop updates its residual in place

        graphs = {"vision_embed": self._capture(stage_embed), "prefix": self._capture(stage_prefix),
                  "denoise": self._capture(self._denoise)}
        if tb not in self.graphs:
            self.graphs[tb] = self._capture(lambda: self._forward(tb))
        graphs["total"] = self.graphs[tb]
        out = {}
        for name, g in graphs.items():
            g.replay()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            out[name] = a.elapsed_time(b) / iters
        return out


class FastDroidPolicy:
    """openpi DROID observation dict -> [H, 8] robot actions through the fast lane (same pre/post-processing
    as the IOProcessor plugin: Pi05DroidCodec)."""

    def __init__(self, fast: Pi05FastPath, codec):
        self.fast = fast
        self.codec = codec

    def prepare(self, obs: dict) -> tuple[list[np.ndarray], list[int]]:
        """The vLLM path's inputs exactly: the codec's prompt (normalised state, token ids, resized images), then
        the multimodal processor's per-image conversion (image_to_uint8: the input itself for 224x224 uint8 client
        images, so the only copy is into the pinned staging buffer)."""
        from pi05_vllm.openpi_compat import image_to_uint8

        spec = self.codec.prompt(self.codec.observation(obs))
        images = [image_to_uint8(im, self.fast.image_size) for im in spec["multi_modal_data"]["image"]]
        return images, spec["prompt_token_ids"]

    def infer_normalized(self, obs: dict) -> np.ndarray:
        images, ids = self.prepare(obs)
        noise = obs.get("noise")
        seed = obs.get("seed")
        return self.fast.infer(images, ids, None if noise is None else np.asarray(noise, np.float32),
                               None if seed is None else int(seed))

    def infer(self, obs: dict) -> np.ndarray:
        ref = self.codec.observation(obs) if getattr(self.codec, "delta_action_dims", 0) else None
        return self.codec.actions(self.infer_normalized(obs), ref)


def graph_node_counts(g: torch.cuda.CUDAGraph) -> dict[str, int]:
    """Node counts by type ("Kernel", "Memcpy", "Memset", ...) of a graph captured with keep_graph=True."""
    from cuda.bindings import runtime as rt

    graph = rt.cudaGraph_t(init_value=g.raw_cuda_graph())
    err, _, n = rt.cudaGraphGetNodes(graph, 0)
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGraphGetNodes: {err}")
    err, nodes, n = rt.cudaGraphGetNodes(graph, n)
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGraphGetNodes: {err}")
    counts: dict[str, int] = {}
    for node in nodes[:n]:
        err, kind = rt.cudaGraphNodeGetType(node)
        name = kind.name.removeprefix("cudaGraphNodeType") if err == rt.cudaError_t.cudaSuccess else "unknown"
        counts[name] = counts.get(name, 0) + 1
    counts["total"] = int(n)
    return counts
