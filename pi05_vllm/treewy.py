"""Differentiable block-64 binary-tree WY Householder orthogonal rotations (`TreeWY64`) for QAT & offline folding.

Every hidden dimension of π0.5 (`1152 = 18x64`, `2048 = 32x64`, `1024 = 16x64`, `head_dim = 256 = 4x64`) is an exact
multiple of 64. `tree_wy64()` forms `B` exact `64x64` orthogonal matrices from `R = 64` Householder reflections in
`log2(R) = 6` parallel batched WY matrix multiplications:

    Q = prod_{r=0}^{R-1} (I - 2 u_r u_r^T) = I - W Y^T,   with (I - W1 Y1^T)(I - W2 Y2^T) = I - [W1, W2 - W1 (Y1^T W2)] [Y1, Y2]^T

Three rotation subspaces commute 100% identically with π0.5's architecture and fold offline into standard checkpoint
weights for `0.00 ms` runtime overhead:
  1. Gemma Prefix residual (`D = 2048 = 32x64`, after `fold_prefix_norms` + optional global `Hadamard(2048)`).
  2. SigLIP zero-mean residual (`D = 1152 = 18x64`, after `fold_siglip_norms`): projecting every reflection vector
     orthogonal to `1_64` enforces `Q 1 = 1` and `Q^T 1 = 1`, preserving both mean and variance and commuting to
     machine precision (`< 1e-13` in fp64) with `LayerNorm(..., ones, zeros)`.
  3. Joint Prefix + Action Expert per-layer MQA `V/O` (`head_dim = 256 = 4x64`): rotating `prefix.v_proj` rows,
     `expert.v_proj` rows, `prefix.o_proj` per-head input cols, and `expert.o_proj` per-head input cols commutes
     identically with both Prefix MQA and Expert cross-MQA (`cat([pv, vs])`), including `kv_only` tail layers.
  4. Optional GeGLU `up_proj` / `down_proj` channel scaling (`gelu(gate) * (s * up)` x `(down / s)`).

Note: Action Expert residual (`D = 1024`) is intentionally NOT rotated because `AdaRMS` multiplies elementwise by
time-dependent vectors `(1 + scale(t))` and `gate(t)`, which do not commute with a static orthogonal matrix.
"""

from __future__ import annotations

import torch
from torch import nn

from pi05_vllm.quant_fold import fold_prefix_norms, fold_siglip_norms, hadamard_signs, rotate_prefix, rotate_rows

BLOCK_DIM = 64

FOLDED_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".layer_norm1.weight",
    ".layer_norm1.bias",
    ".layer_norm2.weight",
    ".layer_norm2.bias",
    "post_layernorm.weight",
    "post_layernorm.bias",
)


def is_folded_norm_key(key: str) -> bool:
    """True for Gemma/SigLIP norm tensors that must remain frozen at 0 / (1, 0) while TreeWY64 rotates across them."""
    if key.startswith("prefix_lm.layers.") and (
        key.endswith(".input_layernorm.weight") or key.endswith(".post_attention_layernorm.weight")
    ):
        return True
    if key.startswith("vision_tower.vision_model.") and (
        key.endswith(".layer_norm1.weight")
        or key.endswith(".layer_norm1.bias")
        or key.endswith(".layer_norm2.weight")
        or key.endswith(".layer_norm2.bias")
        or key.endswith("post_layernorm.weight")
        or key.endswith("post_layernorm.bias")
    ):
        return True
    return False


def tree_wy64(V: torch.Tensor, *, zero_mean: bool = False) -> torch.Tensor:
    """Batched binary-tree WY accumulation of Householder reflections.

    Args:
        V: Unconstrained reflection vectors of shape `[..., R, D]` where `R` is a power of two (typically `64`)
           and `D` is the block size (typically `64`).
        zero_mean: If True, projects every reflection vector orthogonal to `1_D`, guaranteeing `Q @ 1 = 1` and
           exact commutation with `LayerNorm(..., ones, zeros)`.

    Returns:
        Exact orthogonal matrices `Q` of shape `[..., D, D]` in `V`'s dtype (`float32` or `float64`).
    """
    if V.ndim < 2:
        raise ValueError(f"V must have shape [..., R, D], got {tuple(V.shape)}")
    r, d = V.shape[-2], V.shape[-1]
    if r < 1 or (r & (r - 1)) != 0:
        raise ValueError(f"number of reflections R must be a power of two, got {r}")
    lead = V.shape[:-2]
    v = V.reshape(-1, r, d)
    if zero_mean:
        v = v - v.mean(dim=-1, keepdim=True)
    u = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    # Leaf WY factors: each leaf m represents I - W_m Y_m^T = I - 2 u_m u_m^T.
    W = (2.0 * u).unsqueeze(-1)  # [B, R, D, 1]
    Y = u.unsqueeze(-1)          # [B, R, D, 1]
    while W.shape[1] > 1:
        W1, W2 = W[:, 0::2], W[:, 1::2]
        Y1, Y2 = Y[:, 0::2], Y[:, 1::2]
        y1t_w2 = torch.matmul(Y1.transpose(-1, -2), W2)
        W_right = W2 - torch.matmul(W1, y1t_w2)
        W = torch.cat([W1, W_right], dim=-1)
        Y = torch.cat([Y1, Y2], dim=-1)

    eye = torch.eye(d, dtype=v.dtype, device=v.device)
    Q = eye - torch.matmul(W[:, 0], Y[:, 0].transpose(-1, -2))
    return Q.reshape(*lead, d, d)


def init_tree_wy64_identity(
    shape_prefix: tuple[int, ...],
    num_reflections: int = 64,
    block_dim: int = BLOCK_DIM,
    *,
    zero_mean: bool = False,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Parameter:
    """Exact-identity paired-reflection initialization (`v_{2j} = v_{2j+1} = u_j`) without step-0 gradient singularity.

    Because `H_{2j} H_{2j+1} = H_{2j}^2 = I`, `tree_wy64(V)` equals `I` to machine precision at step 0 while the
    Riemannian gradients w.r.t. `v_{2j}` and `v_{2j+1}` are non-zero and opposite across all rotation planes.
    """
    if num_reflections % 2 != 0 or (num_reflections & (num_reflections - 1)) != 0:
        raise ValueError(f"num_reflections must be an even power of two, got {num_reflections}")
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_pairs = num_reflections // 2
    u = torch.randn((*shape_prefix, n_pairs, block_dim), generator=g, dtype=dtype)
    if zero_mean:
        u = u - u.mean(dim=-1, keepdim=True)
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    paired = torch.stack([u, u], dim=-2).reshape(*shape_prefix, num_reflections, block_dim)
    return nn.Parameter(paired.to(device=device))


def _block_right(w: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Multiply last dim `D = B * 64` by `Q^T` (`x' = Q x` for row vectors, `W' = W Q^T` for linear readers)."""
    b, d_blk, _ = Q.shape
    lead = w.shape[:-1]
    x = w.reshape(*lead, b, d_blk)
    return torch.einsum("...bk,bnk->...bn", x, Q.to(device=w.device, dtype=w.dtype)).reshape(*lead, b * d_blk)


def _block_left(w: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Multiply first dim `D = B * 64` by `Q` (`W' = Q W` for linear/conv writers and 1D residual biases)."""
    b, d_blk, _ = Q.shape
    tail = w.shape[1:]
    x = w.reshape(b, d_blk, -1)
    y = torch.einsum("bnk,bkm->bnm", Q.to(device=w.device, dtype=w.dtype), x)
    return y.reshape(b * d_blk, *tail)


def _per_head_right(w: torch.Tensor, Q: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Rotate each attention head's `head_dim = B * 64` input slice of `o_proj [out, num_heads * head_dim]`."""
    out_dim = w.shape[0]
    b, d_blk, _ = Q.shape
    x = w.reshape(out_dim, num_heads, b, d_blk)
    y = torch.einsum("ohbk,bnk->ohbn", x, Q.to(device=w.device, dtype=w.dtype))
    return y.reshape(out_dim, num_heads * b * d_blk)


@torch.no_grad()
def prefold_checkpoint_for_treewy(
    sw: dict[str, torch.Tensor],
    *,
    already_folded: bool = False,
    fold_vit: bool = True,
    hadamard_prefix: bool = True,
    hadamard_seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Fold Gemma/SigLIP norms and optionally apply global `Hadamard(2048)` to the prefix residual stream.

    Returns `(transformed_weights, prefix_hadamard_signs_or_None)`.
    When `already_folded=True`, norm folding is idempotent and static Hadamard is skipped so embeddings are not
    rotated twice.
    """
    out = fold_prefix_norms(sw, dtype=dtype)
    if fold_vit:
        out = fold_siglip_norms(out, dtype=dtype)
    signs = None
    if hadamard_prefix and not already_folded:
        emb = out["prefix_lm.embed_tokens.weight"]
        d_pre = emb.shape[-1]
        signs = hadamard_signs(d_pre, hadamard_seed).to(device=emb.device)
        out = rotate_prefix(out, seed=hadamard_seed, dtype=dtype)
    return out, signs


class TreeWY64Rotator(nn.Module):
    """Learnable `TreeWY64` orthogonal rotations + GeGLU channel balancing for π0.5 QAT with 0-cost offline folding."""

    def __init__(
        self,
        num_text_layers: int,
        num_vit_layers: int,
        *,
        d_prefix: int = 2048,
        d_vit: int = 1152,
        head_dim: int = 256,
        num_heads: int = 8,
        ffn_width: int = 8192,
        num_reflections: int = 64,
        rotate_prefix: bool = True,
        rotate_vit: bool = True,
        rotate_vo: bool = True,
        scale_mlp: bool = True,
        hadamard_signs_pre: torch.Tensor | None = None,
        seed: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if d_prefix % BLOCK_DIM != 0 or d_vit % BLOCK_DIM != 0 or head_dim % BLOCK_DIM != 0:
            raise ValueError(
                f"TreeWY64 requires dimensions divisible by {BLOCK_DIM}: "
                f"d_prefix={d_prefix}, d_vit={d_vit}, head_dim={head_dim}"
            )
        self.num_text_layers = int(num_text_layers)
        self.num_vit_layers = int(num_vit_layers)
        self.d_prefix = int(d_prefix)
        self.d_vit = int(d_vit)
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.ffn_width = int(ffn_width)
        self.num_reflections = int(num_reflections)

        if hadamard_signs_pre is not None:
            self.register_buffer("hadamard_signs_pre", hadamard_signs_pre.to(device=device, dtype=torch.float64))
        else:
            self.hadamard_signs_pre = None

        self.v_pre = (
            init_tree_wy64_identity(
                (self.d_prefix // BLOCK_DIM,), num_reflections, zero_mean=False, seed=seed + 11, device=device, dtype=dtype
            )
            if rotate_prefix
            else None
        )
        self.v_vit = (
            init_tree_wy64_identity(
                (self.d_vit // BLOCK_DIM,), num_reflections, zero_mean=True, seed=seed + 23, device=device, dtype=dtype
            )
            if rotate_vit
            else None
        )
        self.v_vo = (
            init_tree_wy64_identity(
                (self.num_text_layers, self.head_dim // BLOCK_DIM),
                num_reflections,
                zero_mean=False,
                seed=seed + 37,
                device=device,
                dtype=dtype,
            )
            if rotate_vo
            else None
        )
        self.log_s_up = (
            nn.Parameter(torch.zeros((self.num_text_layers, self.ffn_width), device=device, dtype=dtype))
            if scale_mlp
            else None
        )
        self._cached_q_pre: torch.Tensor | None = None
        self._cached_q_vo: torch.Tensor | None = None

    def compute_rotations(self) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        q_pre = tree_wy64(self.v_pre, zero_mean=False) if self.v_pre is not None else None
        q_vit = tree_wy64(self.v_vit, zero_mean=True) if self.v_vit is not None else None
        q_vo = tree_wy64(self.v_vo, zero_mean=False) if self.v_vo is not None else None
        self._cached_q_pre = q_pre
        self._cached_q_vo = q_vo
        return q_pre, q_vit, q_vo

    def apply_to_weights(
        self,
        weights: dict[str, torch.Tensor],
        *,
        include_embed_tokens: bool = False,
        embed_chunk: int = 8192,
    ) -> dict[str, torch.Tensor]:
        """Return a new weight dict with all learnable `TreeWY64` rotations and GeGLU scales applied differentiably.

        During training steps (`include_embed_tokens=False`), `prefix_lm.embed_tokens.weight` is left untouched and
        `rotate_text_embeddings()` rotates only the active `[B, T, 2048]` token embeddings per step. At export
        (`include_embed_tokens=True`), `Q_pre` is folded into the full embedding table offline in chunks.
        """
        q_pre, q_vit, q_vo = self.compute_rotations()
        out = dict(weights)

        # 1. SigLIP zero-mean residual rotation (commutes with folded LayerNorm(..., ones, zeros))
        if q_vit is not None:
            emb_p = "vision_tower.vision_model.embeddings."
            for k in (emb_p + "patch_embedding.weight", emb_p + "patch_embedding.bias"):
                if k in out:
                    out[k] = _block_left(out[k], q_vit)
            if emb_p + "position_embedding.weight" in out:
                out[emb_p + "position_embedding.weight"] = _block_right(out[emb_p + "position_embedding.weight"], q_vit)
            for i in range(self.num_vit_layers):
                p = f"vision_tower.vision_model.encoder.layers.{i}."
                for name in ("q_proj", "k_proj", "v_proj"):
                    k = f"{p}self_attn.{name}.weight"
                    if k in out:
                        out[k] = _block_right(out[k], q_vit)
                for k in (f"{p}self_attn.out_proj.weight", f"{p}self_attn.out_proj.bias"):
                    if k in out:
                        out[k] = _block_left(out[k], q_vit)
                if f"{p}mlp.fc1.weight" in out:
                    out[f"{p}mlp.fc1.weight"] = _block_right(out[f"{p}mlp.fc1.weight"], q_vit)
                for k in (f"{p}mlp.fc2.weight", f"{p}mlp.fc2.bias"):
                    if k in out:
                        out[k] = _block_left(out[k], q_vit)
            if "multi_modal_projector.weight" in out:
                out["multi_modal_projector.weight"] = _block_right(out["multi_modal_projector.weight"], q_vit)

        # 2. Gemma prefix residual rotation (commutes with folded RMSNorm(weight=0))
        if q_pre is not None:
            if include_embed_tokens and "prefix_lm.embed_tokens.weight" in out:
                emb = out["prefix_lm.embed_tokens.weight"]
                chunks = [
                    _block_right(emb[r : r + embed_chunk].to(q_pre.dtype), q_pre).to(emb.dtype)
                    for r in range(0, emb.shape[0], embed_chunk)
                ]
                out["prefix_lm.embed_tokens.weight"] = torch.cat(chunks, dim=0)
            for k in ("multi_modal_projector.weight", "multi_modal_projector.bias"):
                if k in out:
                    out[k] = _block_left(out[k], q_pre)
            for i in range(self.num_text_layers):
                p = f"prefix_lm.layers.{i}."
                for name in ("q_proj", "k_proj", "v_proj"):
                    k = f"{p}self_attn.{name}.weight"
                    if k in out:
                        out[k] = _block_right(out[k], q_pre)
                if f"{p}self_attn.o_proj.weight" in out:
                    out[f"{p}self_attn.o_proj.weight"] = _block_left(out[f"{p}self_attn.o_proj.weight"], q_pre)
                for name in ("gate_proj", "up_proj"):
                    k = f"{p}mlp.{name}.weight"
                    if k in out:
                        out[k] = _block_right(out[k], q_pre)
                if f"{p}mlp.down_proj.weight" in out:
                    out[f"{p}mlp.down_proj.weight"] = _block_left(out[f"{p}mlp.down_proj.weight"], q_pre)

        # 3. Joint Prefix + Expert per-layer MQA V/O rotation
        if q_vo is not None:
            for i in range(self.num_text_layers):
                qi = q_vo[i]
                for tower in ("prefix_lm", "expert"):
                    p = f"{tower}.layers.{i}.self_attn."
                    if p + "v_proj.weight" in out:
                        out[p + "v_proj.weight"] = _block_left(out[p + "v_proj.weight"], qi)
                    if p + "o_proj.weight" in out:
                        out[p + "o_proj.weight"] = _per_head_right(out[p + "o_proj.weight"], qi, self.num_heads)

        # 4. Exact GeGLU channel scaling (up_proj rows * s, down_proj cols / s)
        if self.log_s_up is not None:
            for i in range(self.num_text_layers):
                ku = f"prefix_lm.layers.{i}.mlp.up_proj.weight"
                kd = f"prefix_lm.layers.{i}.mlp.down_proj.weight"
                if ku in out and kd in out:
                    s = self.log_s_up[i].clamp(-1.5, 1.5).exp().to(device=out[ku].device, dtype=out[ku].dtype)
                    out[ku] = out[ku] * s[:, None]
                    out[kd] = out[kd] / s[None, :]

        return out

    def rotate_text_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Apply live `Q_pre` to `[B, T, 2048]` text embeddings during QAT so `embed_tokens` stays frozen."""
        if self.v_pre is None:
            return x
        q_pre = self._cached_q_pre if self._cached_q_pre is not None else tree_wy64(self.v_pre, zero_mean=False)
        return _block_right(x.to(q_pre.dtype), q_pre).to(x.dtype)

    def rotate_prefix_vec(self, x: torch.Tensor) -> torch.Tensor:
        """Map an unrotated teacher prefix vector (e.g. `tok_ref`) into the student's rotated prefix residual basis."""
        y = x.float()
        if self.hadamard_signs_pre is not None:
            y = rotate_rows(y, self.hadamard_signs_pre).float()
        if self.v_pre is not None:
            q_pre = self._cached_q_pre if self._cached_q_pre is not None else tree_wy64(self.v_pre, zero_mean=False)
            y = _block_right(y, q_pre.detach().to(y.dtype))
        return y.to(x.dtype)

    def rotate_v_vec(self, layer_idx: int, v: torch.Tensor) -> torch.Tensor:
        """Map an unrotated teacher value vector `V` into student layer `layer_idx`'s rotated MQA value basis."""
        if self.v_vo is None:
            return v
        q_vo = self._cached_q_vo if self._cached_q_vo is not None else tree_wy64(self.v_vo, zero_mean=False)
        return _block_right(v.float(), q_vo[layer_idx].detach().float()).to(v.dtype)

    @torch.no_grad()
    def export_weights(
        self,
        masters: dict[str, torch.Tensor],
        frozen_clean: dict[str, torch.Tensor],
        dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        """Fold all learned `TreeWY64` rotations and GeGLU scales offline into a standard checkpoint weight dict."""
        work_dt = torch.float64 if dtype == torch.float64 else torch.float32
        merged = {**{k: v.detach().to(work_dt) for k, v in frozen_clean.items() if k != "prefix_lm.embed_tokens.weight"}}
        if "prefix_lm.embed_tokens.weight" in frozen_clean:
            merged["prefix_lm.embed_tokens.weight"] = frozen_clean["prefix_lm.embed_tokens.weight"].detach()
        for k, m in masters.items():
            merged[k] = m.detach().to(work_dt)
        rotated = self.apply_to_weights(merged, include_embed_tokens=True)
        return {k: v.detach().to(dtype) for k, v in rotated.items()}
