"""Batched, differentiable pi0.5 in plain PyTorch, for training small add-ons against the frozen policy.

The math is bench/cpu_ref.py's (written from the openpi model definition, sharing no code with the serving engine),
moved to the GPU in bf16, batched over frames and noise samples, with SDPA attention and autograd. The checkpoint's
weights are plain tensors held by this object, never nn.Parameters, so nothing here is trainable: gradients flow
through the frozen policy into whatever add-on produced its inputs (token compressors, sampler heads), into LoRA
adapters installed in `lora` (pi05_train/distill.py; every linear the model calls by name can carry one), or into
the weights themselves when a trainer swaps `w` for differentiable copies (layer-pruned students: weights= and
cfg= build the model from a weight dict with any layer counts).

Shapes: B frames, S noise samples per frame, H = action_horizon, A = action_dim (32), P prefix rows.
  vision(pixels [N, 224, 224, 3] uint8, patches=None)        -> [N, T, 2048] image tokens (T = 256 or len(patches))
  text(ids [B, T])                                            -> [B, T, 2048]
  prefix(h [B, P, 2048], pos [B, P], valid [B, P], ...)       -> per-layer (K [B, P, 256] post-RoPE, V [B, P, 256])
  velocity(kv, valid, pos0 [B], x [B, S, H, A], t [B, S])     -> v [B, S, H, A] (and the final hidden state)
  sample(kv, valid, pos0, noise [B, S, H, A], schedule)       -> x0 [B, S, H, A]
Prefix rows may be right-padded (valid False): padded keys are masked and their positions are ignored. The prefix
is bidirectional; the action rows attend to every valid prefix row and to each other, as in openpi.
"""

from __future__ import annotations

import glob
import json
import math
import pathlib

import torch
import torch.nn.functional as F

from pi05_vllm.lossy import hier128_stage2_layer, vit_layer_groups
from pi05_vllm.token_select import hier128_wrist_pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
NEG = -1e30  # additive mask value (finite: fully masked rows cannot occur, every frame has valid rows)


def rms_norm(x: torch.Tensor, w: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """Gemma RMSNorm in fp32: x * rsqrt(mean(x^2) + eps) * (1 + w), cast back to x's dtype."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * (1.0 + w.float())
    return y.to(x.dtype)


def pool2x2(x: torch.Tensor) -> torch.Tensor:
    """[N, 256, D] tokens of a 16x16 patch grid -> [N, 64, D] means of 2x2 cells (fp32), row-major over the 8x8 cells."""
    n, t, d = x.shape
    g = int(round(t ** 0.5))
    if g * g != t or g % 2:
        raise ValueError(f"{t} tokens are not an even square grid")
    return x.view(n, g // 2, 2, g // 2, 2, d).float().mean(dim=(2, 4)).reshape(n, t // 4, d).to(x.dtype)


def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10_000.0) -> torch.Tensor:
    """openpi _apply_rope (split halves). x [..., T, D], pos broadcastable to [..., T] (fractional allowed)."""
    d = x.shape[-1]
    inv = base ** (-(2.0 / d) * torch.arange(d // 2, dtype=torch.float32, device=x.device))
    rad = pos.float()[..., None] * inv
    cos, sin = torch.cos(rad), torch.sin(rad)
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


def posemb_sincos(t: torch.Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """openpi pi0.posemb_sincos in fp32."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float32, device=t.device)
    period = min_period * (max_period / min_period) ** fraction
    s = t.float()[..., None] * (2 * math.pi / period)
    return torch.cat([torch.sin(s), torch.cos(s)], dim=-1)


def plain_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    """F.scaled_dot_product_attention from basic operations (fp32 softmax), for forward-mode differentiation that is itself differentiated
    (train_diff.py --derivative-step 0): the SDPA kernels have no forward mode, and softmax's own rule works in place."""
    s = (q @ k.transpose(-1, -2)).float() * q.shape[-1] ** -0.5
    if attn_mask is not None:
        s = s + attn_mask.float()
    e = (s - s.detach().amax(-1, keepdim=True)).exp()
    return (e / e.sum(-1, keepdim=True)).to(v.dtype) @ v


def plain_layer_norm(x: torch.Tensor, shape, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    """F.layer_norm from basic operations in fp32: on the GPU its forward mode returns an fp32 tangent for a bf16 input."""
    c = x.float() - x.float().mean(-1, keepdim=True)
    return (c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + eps) * w.float() + b.float()).to(x.dtype)


# every attention and SigLIP layer norm of Pi05Torch; the plain ones while train_diff.py differentiates forward
attention, layer_norm = F.scaled_dot_product_attention, F.layer_norm


def mqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention of q [B, Hq, N, D] over one shared key/value head k, v [B, P, D] with an additive key mask
    [B, 1, 1, P]. The query heads are folded into rows (one head, Hq * N queries), so no backend copies K/V per head:
    with a mask, enable_gqa selects the math backend, which expands K/V to every head in fp32 and keeps the copies for
    the backward pass (the 2-pass sampler run with gradients through the expert ran out of memory on that)."""
    b, hq, n, d = q.shape
    o = attention(q.reshape(b, 1, hq * n, d), k[:, None], v[:, None], attn_mask=mask)
    return o.view(b, hq, n, d)


class Pi05Torch:
    lora: dict | None = None  # name -> (A [r, in], B [out, r], scale); set per instance (distill.LoRA.install)

    def __init__(self, model_dir: str | pathlib.Path = ROOT / "checkpoints/pi05_droid_vllm",
                 device: str | torch.device = "cuda", dtype: torch.dtype = torch.bfloat16, *,
                 weights: dict[str, torch.Tensor] | None = None, cfg: dict | None = None):
        from safetensors.torch import load_file

        self.dir = pathlib.Path(model_dir)  # tokenizer and norm stats; config and weights unless given
        self.cfg = cfg if cfg is not None else json.loads((self.dir / "config.json").read_text())
        self.device, self.dtype = torch.device(device), dtype
        w: dict[str, torch.Tensor] = weights if weights is not None else {}
        if weights is None:
            for f in sorted(glob.glob(str(self.dir / "*.safetensors"))):
                w.update(load_file(f, device=str(self.device)))
        # Linear weights stay [out, in] (F.linear); everything in the compute dtype, frozen.
        self.w = {k: v.to(device=self.device, dtype=dtype).detach().requires_grad_(False) for k, v in w.items()}
        self.lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}  # name -> (A [r, in], B [out, r], s)
        self.L = self.cfg["text_config"]["num_hidden_layers"]
        self.VL = self.cfg["vision_config"]["num_hidden_layers"]
        self.horizon = self.cfg["action_horizon"]
        self.action_dim = self.cfg["action_dim"]
        self.width = self.cfg["action_expert_config"]["hidden_size"]
        # Time conditioning is a function of t only; memoised per distinct t (frozen weights).
        self._cond_cache: dict[float, torch.Tensor] = {}

    def lin(self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
        y = F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"] if bias else None)
        ad = self.lora.get(name) if self.lora else None
        if ad is not None:  # LoRA: y + s B (A x), masters in fp32, cast to the activations' dtype per call
            a, b, s = ad
            y = y + s * F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
        return y

    # ------------------------------------------------------------------------------------------- SigLIP
    def _vision_layer(self, i: int, x: torch.Tensor) -> torch.Tensor:
        W, p = self.w, f"vision_tower.vision_model.encoder.layers.{i}."
        n, t, d = x.shape
        heads, hd = 16, 72
        h = layer_norm(x, (d,), W[p + "layer_norm1.weight"], W[p + "layer_norm1.bias"], 1e-6)
        q, k, v = (self.lin(h, p + f"self_attn.{s}_proj", True).view(n, t, heads, hd).transpose(1, 2) for s in "qkv")
        o = attention(q, k, v).transpose(1, 2).reshape(n, t, d)
        x = x + self.lin(o, p + "self_attn.out_proj", True)
        h = layer_norm(x, (d,), W[p + "layer_norm2.weight"], W[p + "layer_norm2.bias"], 1e-6)
        return x + self.lin(F.gelu(self.lin(h, p + "mlp.fc1", True), approximate="tanh"), p + "mlp.fc2", True)

    def vision(self, pixels_u8: torch.Tensor, patches: torch.Tensor | None = None,
               checkpoint: bool = False, pool_at: int | None = None, drop=(),
               par: tuple[int, int] | None = None, prev: list[torch.Tensor] | None = None,
               record: list[torch.Tensor] | None = None, pool_mode: str = "pool2") -> torch.Tensor:
        """[N, 224, 224, 3] uint8 -> [N, T, 2048] image tokens (or [N // 2, 192, 2048] when pool_at is set and
        pool_mode == 'asym192'); `patches` (long [T]) keeps a subset of the 256 patches (their own position
        embeddings), the rest never enter SigLIP. checkpoint: recompute each layer in the backward pass. pool_at=K
        (lever merge=vit:K): the residual stream is pooled in fp32 before layer K — either 2x2 per image
        (pool_mode='pool2', 64 tokens/image) or asymmetric 2-camera pooling (pool_mode='asym192': camera 0 2x2 -> 64
        tokens, camera 1 1x2 -> 128 tokens, remaining layers run per camera independently). drop: SigLIP layer indices
        that do not run (lever vitdrop=A:B). par=(A, K): the layers from A on run side by side in groups of K."""
        if pool_mode not in ("pool2", "asym192", "hier128"):
            raise ValueError(f"pool_mode must be 'pool2', 'asym192', or 'hier128', got {pool_mode!r}")
        W, p = self.w, "vision_tower.vision_model.embeddings."
        x = pixels_u8.permute(0, 3, 1, 2).to(self.dtype) / 255.0 * 2.0 - 1.0
        x = F.conv2d(x, W[p + "patch_embedding.weight"], W[p + "patch_embedding.bias"], stride=14)
        x = x.flatten(2).transpose(1, 2) + W[p + "position_embedding.weight"]
        if patches is not None:
            if pool_at is not None:
                raise ValueError("pool_at needs the full patch grid")
            x = x[:, patches]
        d = x.shape[-1]
        if pool_at is not None and not 0 <= pool_at < self.VL:
            raise ValueError(f"pool_at={pool_at} is not a SigLIP layer index (0..{self.VL - 1})")
        if par is not None and (drop or pool_at is not None):
            raise ValueError("par runs every layer on the full patch grid: not with drop or pool_at")
        if prev is not None and (par is None or len(prev) != self.VL):
            raise ValueError(f"prev needs par and one input per SigLIP layer ({self.VL})")

        def layer(i: int, x_in: torch.Tensor) -> torch.Tensor:
            if checkpoint and torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(self._vision_layer, i, x_in, use_reentrant=False)
            return self._vision_layer(i, x_in)

        if pool_at is not None and pool_mode in ("asym192", "hier128"):
            if x.shape[0] % 2 != 0:
                raise ValueError(f"pool_mode={pool_mode!r} expects an even number of images (B * 2), got {x.shape[0]}")
            for i in range(pool_at):
                if i in drop:
                    continue
                if record is not None:
                    record.append(x)
                x = layer(i, x)
            b = x.shape[0] // 2
            t = x.shape[1]
            g = int(round(t ** 0.5))
            if g * g != t or g % 2:
                raise ValueError(f"{t} tokens are not an even square grid")
            x2 = x.view(b, 2, t, d)
            x0 = pool2x2(x2[:, 0])
            x1 = x2[:, 1].view(b, g, g // 2, 2, d).float().mean(dim=3).reshape(b, g * (g // 2), d).to(x.dtype)
            if pool_mode == "asym192":
                for i in range(pool_at, self.VL):
                    if i in drop:
                        continue
                    x0 = layer(i, x0)
                    x1 = layer(i, x1)
                p = "vision_tower.vision_model.post_layernorm."
                x0 = self.lin(F.layer_norm(x0, (d,), W[p + "weight"], W[p + "bias"], 1e-6), "multi_modal_projector", True)
                x1 = self.lin(F.layer_norm(x1, (d,), W[p + "weight"], W[p + "bias"], 1e-6), "multi_modal_projector", True)
                return torch.cat([x0, x1], dim=1)
            stage2 = hier128_stage2_layer(pool_at, self.VL)
            for i in range(pool_at, stage2):
                if i in drop:
                    continue
                x0 = layer(i, x0)
                x1 = layer(i, x1)
            x1 = hier128_wrist_pool(x1, grid=g)  # [B, 64, d]
            xb = torch.stack([x0, x1], dim=1).reshape(2 * b, x0.shape[1], d)
            for i in range(stage2, self.VL):
                if i in drop:
                    continue
                xb = layer(i, xb)
            p = "vision_tower.vision_model.post_layernorm."
            xb = F.layer_norm(xb, (d,), W[p + "weight"], W[p + "bias"], 1e-6)
            xb = self.lin(xb, "multi_modal_projector", True)
            return xb.view(b, 2 * x0.shape[1], -1)

        for group in vit_layer_groups(self.VL, par):
            i = group[0]
            if i in drop:
                continue
            if i == pool_at:
                x = pool2x2(x)
            if record is not None:
                if par is not None:
                    raise ValueError("record collects the sequential model's layer inputs: not with par")
                record.append(x)
            if len(group) == 1:
                x = layer(i, x)
                continue
            total = x.float()
            for j in group:
                xj = x
                if prev is not None and j != i:
                    xj = (x.float() + (prev[j].float() - prev[i].float())).to(x.dtype)
                total = total + (layer(j, xj).float() - xj.float())
            x = total.to(x.dtype)
        p = "vision_tower.vision_model.post_layernorm."
        x = F.layer_norm(x, (d,), W[p + "weight"], W[p + "bias"], 1e-6)
        return self.lin(x, "multi_modal_projector", True)

    # ------------------------------------------------------------------------------------------- Gemma prefix
    def text(self, ids: torch.Tensor) -> torch.Tensor:
        return self.w["prefix_lm.embed_tokens.weight"][ids] * torch.tensor(2048**0.5, dtype=self.dtype)

    def _prefix_layer(self, i: int, h, x_in, pos, mask, full: bool):
        """Layer i on normalised input x_in: returns (K, V, new h or None)."""
        W, p = self.w, f"prefix_lm.layers.{i}."
        b, n, _ = x_in.shape
        q = self.lin(x_in, p + "self_attn.q_proj").view(b, n, 8, 256).transpose(1, 2)
        k = rope(self.lin(x_in, p + "self_attn.k_proj"), pos)
        v = self.lin(x_in, p + "self_attn.v_proj")
        if not full:
            return k, v, None
        q = rope(q, pos[:, None])
        o = mqa(q, k, v, mask)
        h = h + self.lin(o.transpose(1, 2).reshape(b, n, 2048), p + "self_attn.o_proj")
        x = rms_norm(h, W[p + "post_attention_layernorm.weight"])
        g = F.gelu(self.lin(x, p + "mlp.gate_proj"), approximate="tanh")
        h = h + self.lin(g * self.lin(x, p + "mlp.up_proj"), p + "mlp.down_proj")
        return k, v, h

    def _prefix_layer_frozen(self, i: int, h, x_in, pos, mask, r: int):
        """Layer i with rows [0, r) frozen (lever freeze): K/V of every row, the rest of the layer for rows [r, P)
        only; the frozen rows of h come back unchanged."""
        W, p = self.w, f"prefix_lm.layers.{i}."
        b, n, _ = x_in.shape
        k = rope(self.lin(x_in, p + "self_attn.k_proj"), pos)
        v = self.lin(x_in, p + "self_attn.v_proj")
        na = n - r
        q = self.lin(x_in[:, r:], p + "self_attn.q_proj").view(b, na, 8, 256).transpose(1, 2)
        q = rope(q, pos[:, r:][:, None])
        o = mqa(q, k, v, mask)
        ha = h[:, r:] + self.lin(o.transpose(1, 2).reshape(b, na, 2048), p + "self_attn.o_proj")
        x = rms_norm(ha, W[p + "post_attention_layernorm.weight"])
        g = F.gelu(self.lin(x, p + "mlp.gate_proj"), approximate="tanh")
        ha = ha + self.lin(g * self.lin(x, p + "mlp.up_proj"), p + "mlp.down_proj")
        return k, v, torch.cat([h[:, :r], ha], dim=1)

    def prefix(self, h: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor, bias: torch.Tensor | None = None,
               skip: int = 0, checkpoint: bool = False,
               freeze: tuple[int, int] | None = None, kv_only: frozenset[int] = frozenset(),
               record: dict[int, torch.Tensor] | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Bidirectional Gemma over [B, P, 2048] rows. pos [B, P] RoPE positions, valid [B, P] bool, bias [B, P]
        optional additive key logit bias (e.g. log token sizes). skip: depth=skip:N of pi05_vllm/lossy.py (the N layers
        before the last one only project K/V, from the residual stream the last full layer leaves). checkpoint:
        recompute each full layer in the backward pass (saves activation memory when training through the prefix).
        freeze: (R, L), lever freeze=img:L of pi05_vllm/lossy.py with R image rows first (pack_prefix, assemble): from
        layer L on, rows [0, R) only project K/V, from the residual stream layer L-1 left them.
        kv_only: any layers that, as skip's, only project K/V (the residual stream passes them unchanged), so the action
        expert keeps every layer's K/V at a fraction of a layer's cost.
        record: a dict whose keys are layer indices; filled with those layers' inputs h (pi05_train/bridge.py)."""
        W = self.w
        mask = torch.where(valid, 0.0, NEG).to(h.dtype)[:, None, None, :]  # [B, 1, 1, P]
        if bias is not None:
            mask = mask + bias.to(h.dtype)[:, None, None, :]
        kv_from = self.L - 1 - skip
        kv = []
        for i in range(self.L):
            if record is not None and i in record:
                record[i] = h
            x = rms_norm(h, W[f"prefix_lm.layers.{i}.input_layernorm.weight"])
            full = i < kv_from and i not in kv_only
            if freeze is not None and full and i >= freeze[1]:
                if checkpoint and torch.is_grad_enabled():
                    k, v, h = torch.utils.checkpoint.checkpoint(self._prefix_layer_frozen, i, h, x, pos, mask,
                                                                freeze[0], use_reentrant=False)
                else:
                    k, v, h = self._prefix_layer_frozen(i, h, x, pos, mask, freeze[0])
            elif checkpoint and full and torch.is_grad_enabled():
                k, v, h = torch.utils.checkpoint.checkpoint(self._prefix_layer, i, h, x, pos, mask, True,
                                                            use_reentrant=False)
            else:
                k, v, h2 = self._prefix_layer(i, h, x, pos, mask, full)
                h = h2 if full else h
            kv.append((k, v))
        return kv

    # ------------------------------------------------------------------------------------------- action expert
    def time_cond(self, t: torch.Tensor) -> torch.Tensor:
        """[M] times -> [M, width] conditioning (time MLP, silu twice)."""
        c = F.silu(self.lin(posemb_sincos(t, self.width).to(self.dtype), "expert.time_mlp_in", True))
        return F.silu(self.lin(c, "expert.time_mlp_out", True))

    def velocity(self, kv, valid: torch.Tensor, pos0: torch.Tensor, x: torch.Tensor, t: torch.Tensor,
                 bias: torch.Tensor | None = None, return_hidden: bool = False, cond: torch.Tensor | None = None):
        """One expert pass. kv: prefix() output for B frames; valid [B, P]; pos0 [B]: RoPE position of the first
        action row (= number of valid prefix rows for a compact prefix); x [B, S, H, A]; t [B, S]. Returns v
        [B, S, H, A] (and the final pre-projection hidden state [B, S, H, width] if return_hidden). cond [B, width]: added
        to every action row's input embedding (pi05_train/bridge.py)."""
        b, s, hz, a = x.shape
        m = b * s
        c = self.time_cond(t.reshape(m))  # [M, width]
        pos = (pos0[:, None] + torch.arange(hz, device=x.device)).float()  # [B, H]
        pos_m = pos.repeat_interleave(s, dim=0)  # [M, H]
        pmask = torch.where(valid, 0.0, NEG).to(self.dtype)
        if bias is not None:
            pmask = pmask + bias.to(self.dtype)
        mask = torch.cat([pmask.repeat_interleave(s, dim=0), torch.zeros(m, hz, dtype=self.dtype, device=x.device)],
                         dim=1)[:, None, None, :]  # [M, 1, 1, P + H]

        def mod(name):
            return self.lin(c, name + ".dense", True)[:, None].chunk(3, dim=-1)  # 3 x [M, 1, width]

        h = self.lin(x.reshape(m, hz, a).to(self.dtype), "expert.action_in_proj", True)
        if cond is not None:
            h = h + cond.to(h.dtype).repeat_interleave(s, dim=0)[:, None]
        for i in range(self.L):
            p = f"expert.layers.{i}."
            scale, shift, gate = mod(p + "input_layernorm")
            xn = rms_norm(h) * (1.0 + scale) + shift
            q = rope(self.lin(xn, p + "self_attn.q_proj").view(m, hz, 8, 256).transpose(1, 2), pos_m[:, None])
            ks = rope(self.lin(xn, p + "self_attn.k_proj"), pos_m)
            vs = self.lin(xn, p + "self_attn.v_proj")
            pk, pv = kv[i]
            keys = torch.cat([pk.repeat_interleave(s, dim=0), ks], dim=1)  # [M, P + H, 256]
            vals = torch.cat([pv.repeat_interleave(s, dim=0), vs], dim=1)
            o = mqa(q, keys, vals, mask)
            h = h + gate * self.lin(o.transpose(1, 2).reshape(m, hz, 2048), p + "self_attn.o_proj")
            scale, shift, gate = mod(p + "post_attention_layernorm")
            xn = rms_norm(h) * (1.0 + scale) + shift
            g = F.gelu(self.lin(xn, p + "mlp.gate_proj"), approximate="tanh")
            h = h + gate * self.lin(g * self.lin(xn, p + "mlp.up_proj"), p + "mlp.down_proj")
        scale, shift, _ = mod("expert.norm")
        hn = rms_norm(h) * (1.0 + scale) + shift
        v = self.lin(hn, "expert.action_out_proj", True).float().view(b, s, hz, a)
        return (v, hn.view(b, s, hz, -1)) if return_hidden else v

    def sample(self, kv, valid, pos0, noise: torch.Tensor, schedule: str = "euler10", noise_scale: float = 1.0,
               bias: torch.Tensor | None = None) -> torch.Tensor:
        """Integrate from t = 1 with a pi05_vllm/sampler.py FlowSchedule (fp32 state). noise [B, S, H, A]."""
        from pi05_vllm.sampler import get_schedule

        sch = get_schedule(schedule)
        x, prev = noise.float() * noise_scale, None
        b, s = noise.shape[:2]
        for t, step, beta in zip(sch.times, sch.steps, sch.betas):
            v = self.velocity(kv, valid, pos0, x, torch.full((b, s), t, device=x.device), bias=bias)
            x, prev = x + step * (v if beta == 0.0 else v + beta * (v - prev)), v
        return x


# ----------------------------------------------------------------------------------------------- inputs


def pack_prefix(model: Pi05Torch, images: torch.Tensor, ids: list[list[int]], patches: torch.Tensor | None = None):
    """Full-prefix inputs for B frames: images [B, C, 224, 224, 3] uint8, ids: B prompt token lists.
    Returns h [B, P, 2048], pos [B, P], valid [B, P], pos0 [B] with image rows first (C x 256, or C x len(patches)
    keeping the original positions 256 c + patch) and the prompt right after, right-padded to the longest prompt."""
    b, c = images.shape[:2]
    img = model.vision(images.flatten(0, 1).to(model.device), patches)  # [B*C, T, 2048]
    t = img.shape[1]
    img = img.view(b, c * t, -1)
    grid = torch.arange(256, device=model.device) if patches is None else patches.to(model.device)
    img_pos = torch.cat([256 * k + grid for k in range(c)]).float()  # original positions of the kept patches
    tl = max(len(x) for x in ids)
    tok = torch.zeros(b, tl, dtype=torch.long, device=model.device)
    tvalid = torch.zeros(b, tl, dtype=torch.bool, device=model.device)
    for i, x in enumerate(ids):
        tok[i, : len(x)] = torch.as_tensor(x, device=model.device)
        tvalid[i, : len(x)] = True
    h = torch.cat([img, model.text(tok)], dim=1)
    pos = torch.cat([img_pos.expand(b, -1), 256.0 * c + torch.arange(tl, device=model.device).float().expand(b, -1)], 1)
    valid = torch.cat([torch.ones(b, c * t, dtype=torch.bool, device=model.device), tvalid], dim=1)
    pos0 = 256.0 * c + torch.tensor([len(x) for x in ids], device=model.device).float()
    return h, pos, valid, pos0


def assemble(model: Pi05Torch, img: torch.Tensor, img_pos: torch.Tensor, img_bias: torch.Tensor | None,
             ids: list[list[int]], cams: int = 2):
    """Prefix inputs from given image rows: img [B, Ni, 2048], img_pos [Ni] (RoPE positions, e.g. a compressor's),
    img_bias [Ni] or None (additive key logit bias). The prompt keeps the positions it has with all 256 * cams image
    tokens present (256 * cams + arange), as the serving engine's token levers do. Returns h, pos, valid, bias, pos0
    (bias None when img_bias is None)."""
    b, ni = img.shape[:2]
    dev = model.device
    tl = max(len(x) for x in ids)
    tok = torch.zeros(b, tl, dtype=torch.long, device=dev)
    tvalid = torch.zeros(b, tl, dtype=torch.bool, device=dev)
    for i, x in enumerate(ids):
        tok[i, : len(x)] = torch.as_tensor(x, device=dev)
        tvalid[i, : len(x)] = True
    h = torch.cat([img.to(model.dtype), model.text(tok)], dim=1)
    pos = torch.cat([img_pos.float().to(dev).expand(b, -1),
                     256.0 * cams + torch.arange(tl, device=dev).float().expand(b, -1)], dim=1)
    valid = torch.cat([torch.ones(b, ni, dtype=torch.bool, device=dev), tvalid], dim=1)
    bias = None
    if img_bias is not None:
        bias = torch.cat([img_bias.float().to(dev).expand(b, -1), torch.zeros(b, tl, device=dev)], dim=1)
    pos0 = 256.0 * cams + torch.tensor([len(x) for x in ids], device=dev).float()
    return h, pos, valid, bias, pos0
