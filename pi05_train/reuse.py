"""Layer reuse across frames for the difference policy (2026-12-17; first numbers: bench/reuse_probe.py).

S runs in full on the earlier frame between calls and keeps what each layer added there (its output minus its input, per row). On a call
only some layers run on the newest frame; each other layer adds its stored amount again:  h <- h + added_old[i]
so an unchanged frame gives S's own prefix. Skipped Gemma layers still project K/V from h, as depth=kv does, and the expert reads
them. Prompt rows are matched by token: the state's digits can change the prompt's length.

A layer set is written "V/G", two Python slices over the 27 SigLIP and the full Gemma layers: "0:27:2/0:16:2", ":/:" for all.
"""

from __future__ import annotations

import difflib

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from pi05_train.model import NEG, Pi05Torch, assemble, rms_norm


def parse(spec: str, vit: int, gemma: int) -> tuple[frozenset, frozenset]:
    """The layers that run on a call."""
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"reuse={spec!r}: want two slices, SigLIP/Gemma")
    out = []
    for part, n in zip(parts, (vit, gemma)):
        out.append(frozenset(range(n)[slice(*(int(x) if x else None for x in part.split(":")))] if ":" in part else ()))
    return out[0], out[1]


def row_map(old: list, new: list, images: int, rows: int, rows_old: int) -> list[int]:
    """For each prefix row of the newest frame, the earlier frame's row whose stored amounts it adds."""
    m = list(range(images))
    for _, i0, i1, j0, j1 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        m += [images + min(i0 + k, max(i1 - 1, i0), len(old) - 1) for k in range(j1 - j0)]
    return (m + [min(r, rows_old - 1) for r in range(len(m), rows)])[:rows]  # the rest is padding


def _layer(fn, checkpoint: bool, *args):
    if checkpoint and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def vision(m: Pi05Torch, imgs: torch.Tensor, run=None, added: list | None = None, record: list | None = None, reuse: bool = True,
           checkpoint: bool = False) -> torch.Tensor:
    """Pi05Torch.vision with the layers in `run` (None: all); record collects what every layer added (with run=None)."""
    W, p = m.w, "vision_tower.vision_model.embeddings."
    x = imgs.permute(0, 3, 1, 2).to(m.dtype) / 255.0 * 2.0 - 1.0
    x = F.conv2d(x, W[p + "patch_embedding.weight"], W[p + "patch_embedding.bias"], stride=14)
    x = x.flatten(2).transpose(1, 2) + W[p + "position_embedding.weight"]
    for i in range(m.VL):
        if run is None or i in run:
            y = _layer(m._vision_layer, checkpoint, i, x)
            if record is not None:
                record.append(y.float() - x.float())
            x = y
        elif reuse:
            x = (x.float() + added[i]).to(m.dtype)
    p = "vision_tower.vision_model.post_layernorm."
    return m.lin(F.layer_norm(x, (x.shape[-1],), W[p + "weight"], W[p + "bias"], 1e-6), "multi_modal_projector", True)


def gemma(m: Pi05Torch, h: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor, skip: int = 0, run=None, added: list | None = None,
          rows: torch.Tensor | None = None, record: list | None = None, reuse: bool = True, checkpoint: bool = False) -> list:
    """Pi05Torch.prefix with the full layers in `run` (None: all). rows [B, P]: row_map of each frame."""
    kv, mask = [], torch.where(valid, 0.0, NEG).to(h.dtype)[:, None, None, :]
    for i in range(m.L):
        x = rms_norm(h, m.w[f"prefix_lm.layers.{i}.input_layernorm.weight"])
        full = i < m.L - 1 - skip
        if full and (run is None or i in run):
            k, v, y = _layer(m._prefix_layer, checkpoint, i, h, x, pos, mask, True)
            if record is not None:
                record.append(y.float() - h.float())
            h = y
        else:
            k, v, _ = m._prefix_layer(i, h, x, pos, mask, False)
            if full and reuse:
                h = (h.float() + added[i].gather(1, rows[..., None].expand(-1, -1, h.shape[2]))).to(h.dtype)
        kv.append((k, v))
    return kv


def passes(m: Pi05Torch, skip: int, sets: tuple, pool, new: torch.Tensor, ids_new: list, old: torch.Tensor, ids_old: list,
           checkpoint: bool = False) -> tuple:
    """((K/V, valid, pos0) of the newest frame with only the layers in sets, the same of the earlier frame with all). pool: image
    tokens [B, 512, 2048] -> (rows, positions), e.g. train_distill.pool2_rows with 2."""
    b, va, ga = len(ids_new), [], []

    def embed(tok, ids):
        img, at = pool(tok.view(b, 512, -1))
        h, pos, valid, _, pos0 = assemble(m, img, at, None, ids)
        return h, pos, valid, pos0, img.shape[1]

    h, pos, valid, pos0, _ = embed(vision(m, old.flatten(0, 1), record=va, checkpoint=checkpoint), ids_old)
    rows_old, before = h.shape[1], (gemma(m, h, pos, valid, skip, record=ga, checkpoint=checkpoint), valid, pos0)
    h, pos, valid, pos0, images = embed(vision(m, new.flatten(0, 1), sets[0], va, checkpoint=checkpoint), ids_new)
    rows = torch.tensor([row_map(list(a), list(c), images, h.shape[1], rows_old) for a, c in zip(ids_old, ids_new)], device=h.device)
    return (gemma(m, h, pos, valid, skip, sets[1], ga, rows, checkpoint=checkpoint), valid, pos0), before
