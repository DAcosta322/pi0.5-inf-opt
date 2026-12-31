"""Exact weight reparameterisations applied before quantisation (Phase 4 of the plan).

All of these leave the model's function unchanged in exact arithmetic; tests/test_cpu.py checks each one in fp64
against the real checkpoint. They only move where the numbers live, so that low-bit weights see fewer outliers:

  fold_prefix_norms     Gemma RMSNorm gains (1 + w) into the input columns of q/k/v and gate/up; gains become 0.
  fold_siglip_norms     SigLIP LayerNorm gain g and bias b into the consumer: W' = W diag(g), c' = c + W b.
  scale_prefix_mlp      GeGLU channel scaling: up rows x s, down columns / s (gelu(gate) * up is linear in up).
  rotate_prefix         a randomized Hadamard rotation of the prefix residual stream, h' = H D h / sqrt(d): readers
                        (q/k/v, gate/up, after norm folding) W' = W D H / sqrt(d), writers (o, down, the image
                        projector, text embeddings) W' = H D W / sqrt(d). RMSNorm without gain is rotation invariant,
                        and the expert reads only the prefix's K/V, which do not change.

State dicts use the checkpoint's names (scripts/convert_checkpoint.py layout: separate q/k/v and gate/up tensors).
Transforms return new dicts in the dtype given (fp32 for production masters, fp64 for the exactness checks).
"""

from __future__ import annotations

import math

import torch

PREFIX = "prefix_lm.layers.{}."
SIGLIP = "vision_tower.vision_model.encoder.layers.{}."


def _layers(sd: dict, fmt: str, probe: str) -> list[int]:
    """Indices of the layers present in sd (any subset: transforms can run one layer at a time)."""
    head, tail = fmt.split("{}")
    out = []
    for key in sd:
        if key.startswith(head) and key.endswith(tail + probe):
            idx = key[len(head) : len(key) - len(tail + probe)]
            if idx.isdigit():
                out.append(int(idx))
    return sorted(out)


def fold_prefix_norms(sd: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    out = dict(sd)
    for i in _layers(sd, PREFIX, "input_layernorm.weight"):
        p = PREFIX.format(i)
        g = sd[p + "input_layernorm.weight"].to(dtype) + 1.0
        for name in ("q_proj", "k_proj", "v_proj"):
            key = f"{p}self_attn.{name}.weight"
            out[key] = sd[key].to(dtype) * g[None, :]
        out[p + "input_layernorm.weight"] = torch.zeros_like(g)
        if p + "post_attention_layernorm.weight" in sd and p + "mlp.gate_proj.weight" in sd:
            g2 = sd[p + "post_attention_layernorm.weight"].to(dtype) + 1.0
            for name in ("gate_proj", "up_proj"):
                key = f"{p}mlp.{name}.weight"
                out[key] = sd[key].to(dtype) * g2[None, :]
            out[p + "post_attention_layernorm.weight"] = torch.zeros_like(g2)
    return out


def fold_siglip_norms(sd: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    out = dict(sd)

    def fold(ln: str, consumers: list[str]) -> None:
        g, b = sd[ln + ".weight"].to(dtype), sd[ln + ".bias"].to(dtype)
        for c in consumers:
            w = sd[c + ".weight"].to(dtype)
            out[c + ".bias"] = sd[c + ".bias"].to(dtype) + w @ b
            out[c + ".weight"] = w * g[None, :]
        out[ln + ".weight"], out[ln + ".bias"] = torch.ones_like(g), torch.zeros_like(b)

    for i in _layers(sd, SIGLIP, "layer_norm1.weight"):
        p = SIGLIP.format(i)
        fold(p + "layer_norm1", [f"{p}self_attn.{n}" for n in ("q_proj", "k_proj", "v_proj")])
        fold(p + "layer_norm2", [p + "mlp.fc1"])
    if "vision_tower.vision_model.post_layernorm.weight" in sd and "multi_modal_projector.weight" in sd:
        fold("vision_tower.vision_model.post_layernorm", ["multi_modal_projector"])
    return out


def scale_prefix_mlp(sd: dict[str, torch.Tensor], scales: dict[int, torch.Tensor],
                     dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """scales[i]: positive [intermediate] vector for layer i (e.g. SmoothQuant-style sqrt(max|a| / max|w|))."""
    out = dict(sd)
    for i, s in scales.items():
        p = PREFIX.format(i)
        s = s.to(dtype)
        if (s <= 0).any():
            raise ValueError("MLP channel scales must be positive (gelu(gate) * up is linear in up only)")
        out[p + "mlp.up_proj.weight"] = sd[p + "mlp.up_proj.weight"].to(dtype) * s[:, None]
        out[p + "mlp.down_proj.weight"] = sd[p + "mlp.down_proj.weight"].to(dtype) / s[None, :]
    return out


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Unnormalised Walsh-Hadamard transform (Sylvester order) along the last dimension (a power of two)."""
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError(f"FWHT needs a power-of-two length, got {d}")
    lead = x.shape[:-1]
    y = x.reshape(-1, d)
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), dim=2)
        h *= 2
    return y.reshape(*lead, d)


def hadamard_signs(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (d,), generator=g, dtype=torch.int64).mul(2).sub(1).to(torch.float64)


def rotate_rows(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Readers / embedding rows: w D H / sqrt(d) (the transform along the last dimension)."""
    d = w.shape[-1]
    return fwht(w * signs.to(device=w.device, dtype=w.dtype)) / math.sqrt(d)


def rotate_cols(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Writers / biases into the residual: H D w / sqrt(d) (the transform along the first dimension)."""
    if w.dim() == 1:
        return rotate_rows(w, signs)
    return rotate_rows(w.t(), signs).t().contiguous()


def rotate_prefix(sd: dict[str, torch.Tensor], seed: int = 0, dtype: torch.dtype = torch.float32,
                  embed_rows: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Needs fold_prefix_norms first (a gain in the original basis would not commute with the rotation).
    embed_rows: rotate only these rows of the text embedding table (tests); default all rows (in chunks)."""
    signs = hadamard_signs(sd["prefix_lm.embed_tokens.weight"].shape[-1], seed)
    return rotate_prefix_layers(rotate_prefix_inputs(sd, signs, dtype, embed_rows), signs, dtype)


def rotate_prefix_inputs(sd: dict[str, torch.Tensor], signs: torch.Tensor, dtype: torch.dtype = torch.float32,
                         embed_rows: torch.Tensor | None = None, out_dtype: torch.dtype | None = None
                         ) -> dict[str, torch.Tensor]:
    """The residual stream's writers before layer 0: text embeddings (rows) and the image projector (outputs).
    out_dtype: round each embedding chunk as it is produced (the full table in fp64 would need 4 GB)."""
    out = dict(sd)
    emb = sd["prefix_lm.embed_tokens.weight"]
    od = out_dtype or dtype
    if embed_rows is not None:
        out["prefix_lm.embed_tokens.weight"] = rotate_rows(emb[embed_rows].to(dtype), signs).to(od)
    else:
        rows = [rotate_rows(emb[i : i + 8192].to(dtype), signs).to(od) for i in range(0, emb.shape[0], 8192)]
        out["prefix_lm.embed_tokens.weight"] = torch.cat(rows)
    out["multi_modal_projector.weight"] = rotate_cols(sd["multi_modal_projector.weight"].to(dtype), signs)
    out["multi_modal_projector.bias"] = rotate_cols(sd["multi_modal_projector.bias"].to(dtype), signs)
    return out


def rotate_prefix_layers(sd: dict[str, torch.Tensor], signs: torch.Tensor,
                         dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """Readers (q/k/v, gate/up) and writers (o, down) of the layers present in sd (folded norms required)."""
    for key, t in sd.items():
        if key.endswith("layernorm.weight") and key.startswith("prefix_lm.layers.") and torch.count_nonzero(t):
            raise ValueError(f"{key}: fold the prefix norm gains before rotating")
    out = dict(sd)
    for i in _layers(sd, PREFIX, "input_layernorm.weight"):
        p = PREFIX.format(i)
        for name in ("q_proj", "k_proj", "v_proj"):
            key = f"{p}self_attn.{name}.weight"
            out[key] = rotate_rows(sd[key].to(dtype), signs)
        if p + "self_attn.o_proj.weight" in sd:
            out[p + "self_attn.o_proj.weight"] = rotate_cols(sd[p + "self_attn.o_proj.weight"].to(dtype), signs)
        if p + "mlp.gate_proj.weight" in sd:
            for name in ("gate_proj", "up_proj"):
                key = f"{p}mlp.{name}.weight"
                out[key] = rotate_rows(sd[key].to(dtype), signs)
            out[p + "mlp.down_proj.weight"] = rotate_cols(sd[p + "mlp.down_proj.weight"].to(dtype), signs)
    return out
