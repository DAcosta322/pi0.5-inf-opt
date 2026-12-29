#!/usr/bin/env python
"""Train a small model as a difference estimator for the prepared track (2026-12-17; idea and first numbers: bench/diff_probe.py).

Between calls the original model finishes its 10 steps on the frame 1/15 s earlier (predicted state in the prompt, read one step late):
x_old. The student S runs one expert pass at time t on that frame as well. On a call only S runs, on the whole newest frame:
  x_t = (1 - t) x_old + t noise;  x = x_old + S(newest) - S(earlier),  S(f) = x_t - t v_S(x_t, t, f)
What S gets wrong on both frames cancels. An unchanged frame still moves the actions a little: S reads them one row apart. The targets are the original
model's cached 10-step samples on the newest frame for the same noises; loss: MSE on the robot dims plus the energy distance (as
train_bridge.py). Every weight of S is trained (fp32 masters, bf16 compute) except the token embedding; gradients go through both frames.

--rank R trains LoRA adapters on S instead of every weight, which a1_pool needs: with every weight at lr 2.5e-5 and 16 frames a step its dev
energy went from 0.0104 to 0.0157 in 1,000 steps (f2).

--reuse V/G: on the newest frame S runs only these layers and reuses what the others added on the earlier frame (pi05_train/reuse.py); the
checkpoint's config carries the setting.

--derivative K trains S for a call that runs only its first K SigLIP layers on the newest frame (pi05_train/derivative.py; REPORT.md, "The
derivative policy"): S(newest) is replaced by S(earlier) + J (h(newest) - h(earlier)), h the hidden state before SigLIP layer K, J the
derivative taken between calls, both with the prepared prompt. J's product is the central difference of S at h(earlier) +- --derivative-step
times the change, so gradients reach S's response itself. The evaluation adds "cap_": the correction shortened beyond 5 std.

--rows same reads the original model's finished actions at the same rows instead of one step late, and S gives only the reaction to the newest
frame for the same noise: x = X(earlier) + S(newest) - S(earlier). With --derivative, S's derivative then stands in for the original's.

--extra adds two small trained parts that read the robot state a call has and the prepared prompt only predicted: a vector added to the
expert's input (its effect is part of the derivative, like the images'), and a correction of the first actions from the states and the
earlier frame's actions. Both start at zero; a call runs them on the CPU in microseconds. --extra image also adds a small transformer that reads
the SigLIP state a --derivative call computes anyway, on the newest and the earlier frame, and corrects the first 8 actions: the part of the
change that is not linear.

--mean avg|input moves every sample of a frame by the same amount, for an S too small to get each sample's own change right (f1's errors
were mostly noise per sample: averaging its correction over 8 noises took R1's out-of-cloud excess from 7.0 to 3.8 points). avg: the mean of
--group corrections, one expert pass each; input: one pass on the mean of --group finished actions, without noise. The loss is then the
squared error of that mean change against the original model's (over the samples of the frame). --calm c divides a frame's loss by
(its actions' variance across noises / the typical one + c): the frames where the original model is nearly certain cause most of the
out-of-cloud actions, and they are 13% of the plain loss.

--aug and --far: train_bridge.py's. Dev evaluation: R1's energy coefficient on clean dev frames ("e_coef"; "old_e_coef" is x_old alone), its out-of-cloud excess in points ("ooc"),
and, with --eval-news N, on N frames per perturbation kind where only the newest frame is perturbed ("news_").
Saves <out>/student.pt (--auto-resume continues from it); --export DIR writes a checkpoint with the averaged weights.

  python -m pi05_train.train_diff --student checkpoints/s1 --tokens pool2 --max-minutes 120 --out results/train/f1 --export checkpoints/f1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import threading
import time

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train import model as lib  # noqa: E402
from pi05_train import reuse as reuse_lib  # noqa: E402
from pi05_train.distill import CacheSet, LoRA, export_checkpoint, lora_targets  # noqa: E402
from pi05_train.model import Pi05Torch, assemble, pack_prefix  # noqa: E402
from pi05_train.train_bridge import Pairs, augment, collate, eval_pairs, teach, to_device  # noqa: E402
from pi05_train.train_distill import (FROZEN, WeightAverage, energy_coefficient, energy_distance,  # noqa: E402
                                      pool2_rows, weighted_mse)


class ImageFix(torch.nn.Module):
    """--extra image: SigLIP's states before layer `cut` on both frames [B, 2, 256, 1152], as 2x2 means, with one token each for the robot state
    and the earlier frame's actions and 8 output tokens -> [B, S, 8, 8]."""

    def __init__(self, width: int = 384, depth: int = 4):
        super().__init__()
        nn = torch.nn
        self.new, self.diff, self.pos = nn.Linear(1152, width), nn.Linear(1152, width, bias=False), nn.Parameter(0.02 * torch.randn(138, width))
        self.state, self.acts = nn.Linear(40, width), nn.Linear(64, width)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(width, width // 64, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True)
                                    for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(width), nn.Linear(width, 8)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h0: torch.Tensor, h1: torch.Tensor, s: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        (b, n), scale = start.shape[:2], torch.rsqrt(h1.float().var(-1, keepdim=True) + 1e-6)
        cells = lambda h: h.view(b, 2, 8, 2, 8, 2, 1152).mean(dim=(3, 5)).view(b, 128, 1152)  # noqa: E731
        x = self.new(cells((h0.float() - h0.float().mean(-1, keepdim=True)) * scale)) + self.diff(4.0 * cells((h0.float() - h1.float()) * scale))
        x = torch.cat([x[:, None].expand(-1, n, -1, -1), self.state(s)[:, None, None].expand(-1, n, -1, -1), self.acts(start[:, :, None]),
                       torch.zeros(b, n, 8, x.shape[-1], device=x.device, dtype=x.dtype)], dim=2) + self.pos
        x = x.flatten(0, 1)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, -8:])).view(b, n, 8, 8)


class Extra(torch.nn.Module):
    """--extra: cond(states) [B, width] for the expert's input, fix(states, x_old) [B, S, H - 1, 8] added to the actions."""

    def __init__(self, width: int, rows: int, hidden: int = 256, image: bool = False):
        super().__init__()
        self.image = ImageFix() if image else None
        nn, self.rows = torch.nn, rows
        self.enc = nn.Sequential(nn.Linear(8, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.head = nn.Sequential(nn.Linear(40 + 64, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, rows * 8))
        for last in (self.enc[-1], self.head[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def moved(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (16.0 * (a.float() - b.float())).clamp(-4.0, 4.0)

    def cond(self, s: dict) -> torch.Tensor:
        return self.enc(self.moved(s["s_new"], s["s_pred"]))

    def fix(self, s: dict, start: torch.Tensor, h: tuple | None = None) -> torch.Tensor:
        """h: the SigLIP states (newest, earlier) [B, 2, 256, 1152] for the image part."""
        b, n = start.shape[:2]
        x = torch.cat([s["s_new"].float(), s["s_pred"].float(), s["s_old"].float(), self.moved(s["s_new"], s["s_pred"]),
                       self.moved(s["s_new"], s["s_old"])], dim=-1)
        acts = start[:, :, :8, :8].float().flatten(2)
        out = 0.15 * self.head(torch.cat([x[:, None].expand(-1, n, -1), acts], dim=-1)).view(b, n, self.rows, 8)
        if self.image is None:
            return out
        with torch.autocast(start.device.type, torch.bfloat16):
            more = self.image(*h, x, acts).float()
        return out + 0.15 * F.pad(more, (0, 0, 0, self.rows - 8))


class DiffStudent:
    """The trained model S: a checkpoint with fp32 master weights."""

    mean, group = "", 8  # one correction per sample; "avg" | "input": one per `group` samples
    cut, dstep = 0, 0.5  # --derivative (0: S runs whole on the newest frame), --derivative-step
    rows, extra, seen = "late", None, None  # --rows, --extra; the SigLIP states of the last derivative

    def __init__(self, path, tokens: str, time: float, device: str = "cuda", dtype=torch.bfloat16, reuse: str | None = None, rank: int = 0,
                 mean: str | None = None, group: int | None = None, cut: int | None = None, dstep: float = 0.5,
                 rows: str | None = None, extra: bool | str | None = None):
        self.m = Pi05Torch(str(path), device=device, dtype=dtype)
        self.tokens, self.time = tokens, time
        note = self.m.cfg.get("distilled") or {}
        self.mean, self.group = note.get("mean", "") if mean is None else mean, int(note.get("group", 8) if group is None else group)
        self.cut, self.dstep = int(note.get("derivative", 0) if cut is None else cut), dstep
        self.rows = note.get("rows", "late") if rows is None else rows
        self.extra_kind = note.get("extra", False) if extra is None else extra
        if self.extra_kind:
            if self.extra_kind == "image" and not self.cut:
                raise ValueError("--extra image reads the SigLIP state of --derivative")
            self.extra = Extra(self.m.width, self.m.horizon - 1, image=self.extra_kind == "image").to(device)
            if (pathlib.Path(path) / "extra.pt").exists():
                self.extra.load_state_dict(torch.load(pathlib.Path(path) / "extra.pt", map_location=device, weights_only=True))
        self.skip, self.reuse = int(note.get("skip", 0)), note.get("reuse", "") if reuse is None else reuse
        self.sets = reuse_lib.parse(self.reuse, self.m.VL, self.m.L - 1 - self.skip) if self.reuse else None
        self.lora = None
        if rank:
            self.lora, self.masters = LoRA(self.m, lora_targets(self.m, ["siglip", "prefix", "expert"], self.skip), rank=rank), {}
            self.lora.install(self.m)
            return
        # weights that S's one pass never reads get no master: the last layers' unused halves have no gradient
        self.masters = {k: v.detach().float().clone().requires_grad_(True) for k, v in self.m.w.items() if k not in FROZEN}

    def trained(self) -> dict[str, torch.Tensor]:
        """Every trained tensor (fp32) by name."""
        more = {} if self.extra is None else {f"extra.{k}": v for k, v in self.extra.named_parameters()}
        if self.lora is None:
            return {**self.masters, **more}
        return {**{f"{n}.{s}": t for n, ab in self.lora.ab.items() for s, t in zip("ab", ab)}, **more}

    def to_rows(self, noise: torch.Tensor) -> torch.Tensor:
        """The newest frame's noises [B, S, H, A] in the rows of the actions finished on the earlier frame."""
        return torch.roll(noise, 1, dims=2) if self.rows == "late" else noise

    def start(self, x_old: torch.Tensor) -> torch.Tensor:
        """The earlier frame's finished actions as the newest frame's first H - 1."""
        return x_old[:, :, 1:] if self.rows == "late" else x_old[:, :, :-1]

    def merged(self) -> dict[str, torch.Tensor]:
        """S's weights as they stand, for export."""
        self.refresh()
        return self.m.w if self.lora is None else self.lora.merged(self.m.w)

    def refresh(self) -> None:
        """Compute copies of the masters (differentiable casts when grad is enabled)."""
        self.m.w.update({k: v.to(self.m.dtype) for k, v in self.masters.items()})

    def prefix(self, imgs: torch.Tensor, ids: list, checkpoint: bool = False):
        tok = self.m.vision(imgs.flatten(0, 1), checkpoint=checkpoint).view(len(ids), 512, -1)
        if self.tokens == "pool2":
            img, at = pool2_rows(tok, 2)
        else:
            img, at = tok, torch.arange(512, device=tok.device).float()
        h, pos, valid, _, pos0 = assemble(self.m, img, at, None, ids)
        return self.m.prefix(h, pos, valid, skip=self.skip, checkpoint=checkpoint), valid, pos0

    def correct(self, x_old: torch.Tensor, noise: torch.Tensor, new: torch.Tensor, ids_new: list, old: torch.Tensor,
                ids_old: list, checkpoint: bool = False, states: dict | None = None) -> torch.Tensor:
        """x_old, noise [B, S, H, A] in the earlier frame's rows (to_rows(); late: row j + 1 is the newest frame's action j) ->
        [B, S, H - 1, A], the newest frame's actions. Both frames go through S as one batch. states: s_new, s_pred, s_old for --extra."""
        t, (b, s, h, a) = self.time, x_old.shape
        if not self.mean:
            cond = None if self.extra is None else self.extra.cond(states)
            x = self.start(x_old) - t * self._change((1.0 - t) * x_old + t * noise, new, ids_new, old, ids_old, checkpoint, cond)
            return x if self.extra is None else x + F.pad(self.extra.fix(states, self.start(x_old), self.seen), (0, a - 8)).to(x.dtype)
        if self.rows != "late" or self.extra is not None:
            raise ValueError("--mean: with --rows late and without --extra")
        if s % self.group:
            raise ValueError(f"{s} samples do not divide into groups of {self.group}")
        if self.mean == "input":  # one pass on the group's mean finished actions, no noise
            x_t = (1.0 - t) * x_old.view(b, -1, self.group, h, a).mean(2)
            d = self._change(x_t, new, ids_new, old, ids_old, checkpoint)
        else:
            d = self._change((1.0 - t) * x_old + t * noise, new, ids_new, old, ids_old, checkpoint).view(b, -1, self.group, h - 1, a).mean(2)
        return x_old[:, :, 1:] - t * d.repeat_interleave(self.group, dim=1)

    def _change(self, x_t: torch.Tensor, new: torch.Tensor, ids_new: list, old: torch.Tensor, ids_old: list, checkpoint: bool,
                cond: torch.Tensor | None = None) -> torch.Tensor:
        """v_S(newest) - v_S(earlier) for the inputs x_t [B, S, H, A] (the earlier frame's rows), in the newest frame's rows."""
        t, b, late = self.time, len(ids_new), self.rows == "late"
        if self.cut:
            return self._change_by_derivative(x_t, new, old, ids_old, checkpoint, cond)
        if getattr(self, "sets", None) is not None:
            if not late or cond is not None:
                raise ValueError("--reuse: with --rows late and without --extra")
            pool = (lambda tok: pool2_rows(tok, 2)) if self.tokens == "pool2" else (
                lambda tok: (tok, torch.arange(512, device=tok.device).float()))
            at = torch.full(x_t.shape[:2], t, device=x_t.device)
            a, z = reuse_lib.passes(self.m, self.skip, self.sets, pool, new, ids_new, old, ids_old, checkpoint)
            return self.m.velocity(*a, torch.roll(x_t, -1, dims=2), at).float()[:, :, :-1] - self.m.velocity(*z, x_t, at).float()[:, :, 1:]
        kv, valid, pos0 = self.prefix(torch.cat([new, old]), list(ids_new) + list(ids_old), checkpoint)
        x2 = torch.cat([torch.roll(x_t, -1, dims=2) if late else x_t, x_t])
        more = {} if cond is None else {"cond": torch.cat([cond, 0.0 * cond])}
        v = self.m.velocity(kv, valid, pos0, x2, torch.full(x2.shape[:2], t, device=x2.device), **more).float()
        return v[:b, :, :-1] - (v[b:, :, 1:] if late else v[b:, :, :-1])

    def hidden(self, imgs: torch.Tensor, checkpoint: bool = False) -> torch.Tensor:
        """uint8 [N, 224, 224, 3] -> the state before SigLIP layer `cut` [N, 256, 1152]: what a call computes."""
        W, p = self.m.w, "vision_tower.vision_model.embeddings."
        x = F.conv2d(imgs.permute(0, 3, 1, 2).to(self.m.dtype) / 255.0 * 2.0 - 1.0, W[p + "patch_embedding.weight"],
                     W[p + "patch_embedding.bias"], stride=14).flatten(2).transpose(1, 2) + W[p + "position_embedding.weight"]
        return self._vision_layers(x, 0, self.cut, checkpoint)

    def _vision_layers(self, x: torch.Tensor, a: int, b: int, checkpoint: bool) -> torch.Tensor:
        for i in range(a, b):
            x = reuse_lib._layer(self.m._vision_layer, checkpoint, i, x)
        return x

    def rest(self, h: torch.Tensor, ids: list, checkpoint: bool = False):
        """The prefix from states h [B * 2, 256, 1152] before layer `cut`: (K/V, valid, pos0)."""
        m, p = self.m, "vision_tower.vision_model.post_layernorm."
        x = self._vision_layers(h.to(m.dtype), self.cut, m.VL, checkpoint)
        tok = m.lin(lib.layer_norm(x, (x.shape[-1],), m.w[p + "weight"], m.w[p + "bias"], 1e-6), "multi_modal_projector", True)
        img, at = pool2_rows(tok.view(len(ids), 512, -1), 2)
        g, pos, valid, _, pos0 = assemble(m, img, at, None, ids)
        return m.prefix(g, pos, valid, skip=self.skip, checkpoint=checkpoint), valid, pos0

    def _change_by_derivative(self, x_t: torch.Tensor, new: torch.Tensor, old: torch.Tensor, ids_old: list, checkpoint: bool,
                              cond: torch.Tensor | None = None) -> torch.Tensor:
        b, s = len(ids_old), self.dstep
        h = self.hidden(torch.cat([new, old]).flatten(0, 1), checkpoint).float()
        h1, d = h[2 * b:], h[: 2 * b] - h[2 * b:]
        self.seen = tuple(v.unflatten(0, (b, 2)) for v in (h[: 2 * b], h1))
        if not s:
            return self._exact_derivative(x_t, h1, d, ids_old, cond)
        if self.rows == "same":  # S(earlier) cancels: the derivative alone
            kv, valid, pos0 = self.rest(torch.cat([h1 + s * d, h1 - s * d]), list(ids_old) * 2, checkpoint)
            x2, more = torch.cat([x_t, x_t]), {} if cond is None else {"cond": torch.cat([s * cond, -s * cond])}
            up, down = self.m.velocity(kv, valid, pos0, x2, torch.full(x2.shape[:2], self.time, device=x_t.device), **more).float().chunk(2)
            return ((up - down) / (2 * s))[:, :, :-1]
        kv, valid, pos0 = self.rest(torch.cat([h1 + s * d, h1 - s * d, h1]), list(ids_old) * 3, checkpoint)
        more = {} if cond is None else {"cond": torch.cat([s * cond, -s * cond, 0.0 * cond, 0.0 * cond])}
        ahead = torch.roll(x_t, -1, dims=2)  # the newest frame's rows
        pick = torch.arange(3 * b, device=x_t.device)
        pick = torch.cat([pick, pick[2 * b:]])  # h1 twice: with the newest frame's rows, and with its own
        x4 = torch.cat([ahead, ahead, ahead, x_t])
        v = self.m.velocity([(k[pick], w[pick]) for k, w in kv], valid[pick], pos0[pick], x4,
                            torch.full(x4.shape[:2], self.time, device=x_t.device), **more).float()
        up, down, here, own = v.chunk(4)
        return (here + (up - down) / (2 * s))[:, :, :-1] - own[:, :, 1:]


    def _exact_derivative(self, x_t: torch.Tensor, h1: torch.Tensor, d: torch.Tensor, ids_old: list, cond: torch.Tensor | None) -> torch.Tensor:
        """Forward-mode differentiation along d (and cond): what applying J gives, without a difference's step or its rounding noise. Gradients
        flow through it; attention runs as plain matrix products (model.plain_attention), and nothing is recomputed."""
        import torch.autograd.forward_ad as fwd

        if self.rows != "same":
            raise ValueError("--derivative-step 0: with --rows same")
        dt, saved = self.m.dtype, (lib.attention, lib.layer_norm)
        lib.attention, lib.layer_norm = lib.plain_attention, lib.plain_layer_norm
        try:
            with fwd.dual_level():
                kv, valid, pos0 = self.rest(fwd.make_dual(h1.to(dt), d.to(dt)), list(ids_old), False)
                more = {} if cond is None else {"cond": fwd.make_dual(torch.zeros_like(cond, dtype=dt), cond.to(dt))}
                v = self.m.velocity(kv, valid, pos0, x_t, torch.full(x_t.shape[:2], self.time, device=x_t.device), **more)
                return fwd.unpack_dual(v).tangent.float()[:, :, :-1]
        finally:
            lib.attention, lib.layer_norm = saved


def capped(x: torch.Tensor, start: torch.Tensor, sd: torch.Tensor, cap: float) -> torch.Tensor:
    """x, with each sample's distance from start [..., H, D] (in units of sd [D], over all H) shortened to at most cap."""
    size = ((x - start) / sd).flatten(-2).norm(dim=-1)[..., None, None]
    return start + (x - start) * (cap / size.clamp_min(1e-9)).clamp_max(1.0)


def mean_loss(x: torch.Tensor, y: torch.Tensor, robot: int, typical: torch.Tensor | None = None, calm: float = 0.0) -> torch.Tensor:
    """Squared error of each frame's mean action, x and y [B, S, H, A] on the same noises: later actions count a quarter, as in
    weighted_mse. typical [robot]: the usual variance of an action across noises; with it every dimension is in those units and a frame's
    loss is divided by (its own variance / typical + calm)."""
    w = torch.full((x.shape[2],), 0.25, device=x.device)
    w[:8] = 1.0
    err = (x[..., :robot].float().mean(1) - y[..., :robot].float().mean(1)).pow(2)  # [B, H, robot]
    if typical is None:
        return (err.mean(-1) * w).sum(-1).mean() / w.sum()
    own = (y[:, :, :8, :robot].float().var(1) / typical).mean(dim=(1, 2))  # [B]
    return (((err / typical).mean(-1) * w).sum(-1) / w.sum() / (own + calm)).mean()


def calm_loss(x: torch.Tensor, y: torch.Tensor, cloud: torch.Tensor, robot: int, typical: torch.Tensor, calm: float) -> torch.Tensor:
    """weighted_mse per sample in units of typical [robot], each frame divided by (the variance of its cached samples `cloud` / typical +
    calm)."""
    w = torch.full((x.shape[2],), 0.25, device=x.device)
    w[:8] = 1.0
    err = ((x[..., :robot].float() - y[..., :robot].float()).pow(2) / typical).mean(dim=(1, 3))  # [B, H]
    return ((err * w).sum(-1) / w.sum() / ((cloud[:, :, :8, :robot].float().var(1) / typical).mean(dim=(1, 2)) + calm)).mean()


def out_of_cloud(cand: torch.Tensor, ref: torch.Tensor, null: torch.Tensor) -> torch.Tensor:
    """R1's out-of-cloud share of cand minus that of null (another draw of the original model), in points per frame: [F, S, H, D] each,
    cand's noises unrelated to ref's (scripts/dist_gate.py per_frame)."""
    sigma = ref.var(dim=1).mean(dim=(0, 1)).sqrt()
    c, r, n = ((v / sigma).flatten(2).double() for v in (cand, ref, null))
    own = torch.cdist(r, r) + torch.diag(torch.full((r.shape[1],), float("inf"), dtype=r.dtype, device=r.device))
    tau = own.min(2).values.quantile(0.95, dim=1, keepdim=True)
    return 100.0 * ((torch.cdist(c, r).min(2).values > tau).double().mean(1) - (torch.cdist(n, r).min(2).values > tau).double().mean(1))


@torch.no_grad()
def finished(teacher: Pi05Torch, imgs: torch.Tensor, ids: list, noise: torch.Tensor) -> torch.Tensor:
    """What the GPU does between calls: the original model's 10 steps on the earlier frame. noise: in that frame's rows."""
    h, pos, valid, pos0 = pack_prefix(teacher, imgs, ids)
    return teacher.sample(teacher.prefix(h, pos, valid), valid, pos0, noise, "euler10").float()


@torch.no_grad()
def evaluate(st: DiffStudent, teacher: Pi05Torch, items: list, robot: int, samples: int, memo: dict, batch: int = 8) -> dict:
    gen = torch.Generator(device=teacher.device).manual_seed(4321)
    gen2 = torch.Generator(device=teacher.device).manual_seed(8765)
    refs, got, olds, clouds = [], [], [], []
    for i in range(0, len(items), batch):
        b = to_device(collate(items[i: i + batch]), teacher.device)
        eps = torch.randn(len(b["ids"]), samples, teacher.horizon, teacher.action_dim, device=teacher.device, generator=gen)
        e = st.to_rows(eps)
        if i not in memo:
            other = torch.randn(eps.shape, device=eps.device, generator=gen2)  # unrelated noises: R1's reference cloud
            memo[i] = (teach(teacher, b["new"], b["ids_new"], eps)[:, :, :8, :robot].cpu(), finished(teacher, b["old"], b["ids"], e).cpu(),
                       teach(teacher, b["new"], b["ids_new"], other)[:, :, :8, :robot].cpu())
        clouds.append(memo[i][2])
        x_old = memo[i][1].to(teacher.device)
        refs.append(memo[i][0])
        got.append(st.correct(x_old, e, b["new"], b["ids_new"], b["old"], b["ids"], states=b)[:, :, :8, :robot].float().cpu())
        olds.append(st.start(memo[i][1])[:, :, :8, :robot])
    ref, out = torch.cat(refs), {}
    sd = st.sd = ref.var(1).mean(dim=(0, 1)).sqrt()
    arms = [("", torch.cat(got)), ("old_", torch.cat(olds))]
    if st.cut:
        arms.append(("cap_", capped(arms[0][1], arms[1][1], sd, 5.0)))
    for name, x in arms:
        e = energy_coefficient(x, ref)
        out |= {name + "e_coef": float(e.mean()), name + "e_coef_p95": float(e.quantile(0.95)),
                name + "ooc": float(out_of_cloud(x, torch.cat(clouds), ref).mean()),
                name + "spread": float((x.var(1).mean(dim=(0, 1)).sqrt() / sd).mean()),
                name + "shift_max": float(((x - ref).mean(dim=(0, 1, 2)) / sd).abs().max()),
                name + "shift_rms": float(((x - ref).mean(dim=(1, 2)) / sd).pow(2).mean().sqrt())}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"), help="the original model")
    p.add_argument("--student", default=str(ROOT / "checkpoints/s1"))
    p.add_argument("--tokens", default="pool2", choices=("pool2", "all"))
    p.add_argument("--time", type=float, default=0.7, help="t of the student's one expert pass")
    p.add_argument("--rank", type=int, default=0, help="train LoRA adapters of this rank; 0: every weight")
    p.add_argument("--mean", default=None, choices=("", "avg", "input"), help="one correction per --group samples (default: the checkpoint's)")
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--calm", type=float, default=0.0, help="with --mean: weight the frames by 1 / (variance across noises + this); 0: equally")
    p.add_argument("--derivative", type=int, default=None, help="SigLIP layers that run on a call, the rest as a derivative; 0: S runs whole "
                   "(default: the checkpoint's)")
    p.add_argument("--derivative-step", type=float, default=0.5, help="half the difference's width, in units of the change; 0: forward-mode "
                   "differentiation, as exact as the derivative a robot would apply (differences carry bf16 rounding noise / step)")
    p.add_argument("--rows", default=None, choices=("late", "same"), help="how the earlier frame's actions are read (default: the checkpoint's)")
    p.add_argument("--extra", nargs="?", const="state", default=None, choices=("state", "image"), help="the trained parts that read the newest "
                   "robot state; image: and a small transformer on the newest frame's SigLIP state")
    p.add_argument("--extra-lr", type=float, default=1e-3)
    p.add_argument("--reuse", default=None, help="SigLIP/Gemma layers that run on a call, e.g. 0:27:2/0:16:2 (default: the checkpoint's)")
    p.add_argument("--train", default="data/droid_train,data/droid_train2")
    p.add_argument("--teacher-cache", default="data/teacher_cache/s8,data/teacher_cache/s8_t2")
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--aug", type=float, default=0.25)
    p.add_argument("--aug-both", type=float, default=0.0, help="share of the changed newest frames whose earlier frame gets the same change")
    p.add_argument("--far", type=float, default=0.2)
    p.add_argument("--far-lag", type=int, default=4)
    p.add_argument("--eval-frames", type=int, default=128)
    p.add_argument("--eval-news", type=int, default=16)
    p.add_argument("--eval-samples", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--energy-weight", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--steps", type=int, default=10**6)
    p.add_argument("--max-minutes", type=float, default=120)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--load-limit", type=float, default=0, help="exit with status 75 when loading takes longer than this many minutes "
                   "(f1 once waited 49 minutes on a slow machine); 0: no limit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--export", default="")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log, t0 = (out / "log.jsonl").open("a"), time.time()
    guard = threading.Timer(60 * args.load_limit, lambda: (print("[load] over --load-limit", flush=True), os._exit(75)))
    guard.daemon = True
    if args.load_limit:
        guard.start()

    def emit(rec: dict) -> None:
        rec["time"] = time.strftime("%H:%M:%S")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    teacher = Pi05Torch(args.model, device="cuda", dtype=torch.bfloat16)
    robot = int(teacher.cfg.get("robot_action_dim", 8))
    st = DiffStudent(args.student, args.tokens, args.time, reuse=args.reuse, rank=args.rank, mean=args.mean, group=args.group,
                     cut=args.derivative, dstep=args.derivative_step, rows=args.rows, extra=args.extra)
    if st.cut and (st.sets or args.tokens != "pool2"):
        raise SystemExit("--derivative: with --tokens pool2 and without --reuse")
    typical = None
    pairs = Pairs([d for d in args.train.split(",") if d], args.model, True, args.far, args.far_lag)
    cache = CacheSet([d for d in args.teacher_cache.split(",") if d], pairs.train, args.model)
    usable = pairs.usable(cache.usable_indices())
    dev = eval_pairs(args.dev, args.model, args.eval_frames, predict=True)
    news = eval_pairs(args.dev, args.model, args.eval_frames, args.eval_news, perturb_old=False, predict=True)[len(dev):]
    save_path, start, train_s0, saved = out / "student.pt", 0, 0.0, None
    if args.auto_resume and save_path.exists():
        saved = torch.load(save_path, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for k, v in st.trained().items():
                v.copy_(saved["weights"][k].to(v.device, v.dtype))
        start, train_s0 = saved["step"], saved["train_s"]
        emit({"event": "resume", "step": start})
    params = list(st.trained().values())
    ema = WeightAverage(params, args.ema)
    if saved is not None:
        ema.load_state_dict(saved["ema"])
    own = {id(v) for v in st.extra.parameters()} if st.extra is not None else set()
    groups = [{"params": [v for v in params if id(v) not in own]}] + ([{"params": [v for v in params if id(v) in own], "lr": args.extra_lr}] if own else [])
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    guard.cancel()
    emit({"event": "start", "train_frames": len(usable), "dev_frames": len(dev), "args": vars(args),
          "params": sum(x.numel() for x in params), "load_s": round(time.time() - t0, 1)})
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(pairs, usable), batch_size=args.batch, shuffle=True,
                                         num_workers=args.workers, collate_fn=collate, drop_last=True,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    memo, memo_news = {}, {}
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1 + start)

    def scores() -> dict:
        with torch.no_grad():
            st.refresh()
        out = evaluate(st, teacher, dev, robot, args.eval_samples, memo)
        if news:
            out |= {"news_" + k: v for k, v in evaluate(st, teacher, news, robot, args.eval_samples, memo_news).items()}
        return out

    def run_eval(step: int) -> None:
        if step > start:
            emit({"event": "eval_raw", "step": step, **scores()})
        with ema.applied():
            emit({"event": "eval", "step": step, **scores()})

    def save(step: int) -> None:
        torch.save({"weights": {k: v.detach().cpu() for k, v in st.trained().items()}, "ema": ema.state_dict(), "step": step,
                    "train_s": train_s0 + time.time() - t_run, "args": vars(args)}, save_path.with_suffix(".tmp"))
        os.replace(save_path.with_suffix(".tmp"), save_path)

    t_run, step, seen = time.time(), start, 0
    run_eval(start)
    t_run = time.time()

    def frac() -> float:
        return min(1.0, max(step / args.steps, (train_s0 + time.time() - t_run) / (60 * args.max_minutes)))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * frac())))
    while frac() < 1.0:
        for b in loader:
            b = to_device(b, "cuda")
            pts, _, fin = cache.trajectory(b["n"])
            eps, y = pts[:, :, 0].to("cuda", non_blocking=True).float(), fin.to("cuda", non_blocking=True).float()
            if args.aug:
                state, plain_old = gen.get_state(), b["old"]
                b["new"], changed = augment(b["new"], args.aug, gen)
                if args.aug_both:  # a lasting change (R1's perturbed frames): the same draws on the earlier frame
                    end = gen.get_state()
                    gen.set_state(state)
                    both = changed & (torch.rand(len(changed), device="cuda") < args.aug_both)
                    b["old"] = torch.where(both[:, None, None, None, None], augment(plain_old, args.aug, gen)[0], plain_old)
                    gen.set_state(end)
                c = changed.nonzero()[:, 0]
                if len(c):  # the cached targets belong to the unchanged images
                    y[c] = teach(teacher, b["new"][c], [b["ids_new"][i] for i in c.tolist()], eps[c])
            pick = torch.randperm(cache.samples)[: args.samples]
            noise = st.to_rows(eps[:, pick])
            x_old = finished(teacher, b["old"], b["ids"], noise)
            st.refresh()
            x = st.correct(x_old, noise, b["new"], b["ids_new"], b["old"], b["ids"], checkpoint=True, states=b)
            if st.mean:
                if args.calm:  # each dimension's variance across noises, averaged over the frames seen so far
                    seen_var = y[:, :, :8, :robot].var(1).mean(dim=(0, 1))
                    typical = seen_var if typical is None else typical + (seen_var - typical) / min(step + 1 - start, 1000)
                goal = lambda v, y=y, pick=pick, typical=typical: mean_loss(  # noqa: E731
                    v, y[:, pick][:, :, :-1], robot, typical, args.calm
                )
            elif args.calm:  # every sample's own error, the calm frames weighted up
                seen_var = y[:, :, :8, :robot].var(1).mean(dim=(0, 1))
                typical = seen_var if typical is None else typical + (seen_var - typical) / min(step + 1 - start, 1000)
                goal = lambda v, y=y, pick=pick, typical=typical: calm_loss(  # noqa: E731
                    v, y[:, pick][:, :, :-1], y, robot, typical, args.calm
                )
            else:
                goal = lambda v, y=y, pick=pick: weighted_mse(v, y[:, pick][:, :, :-1], robot)  # noqa: E731
            loss_v = goal(x)
            with torch.no_grad():
                base = goal(st.start(x_old))
            loss_e = energy_distance(x[:, :, :8, :robot], y[:, :, :8, :robot], pair=pick).mean()
            opt.zero_grad(set_to_none=True)
            (loss_v + args.energy_weight * loss_e).backward()
            gn = torch.nn.utils.clip_grad_norm_([q for q in params if q.grad is not None], 1.0)
            opt.step()
            sched.step()
            ema.update()
            step, seen = step + 1, seen + len(b["ids"])
            if step % 50 == 0 or step <= 2:
                emit({"event": "train", "step": step, "loss_v": float(loss_v.detach()), "loss_v_old": float(base),
                      "loss_e": float(loss_e.detach()), "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                      "frames_per_s": round(seen / (time.time() - t_run), 1)})
            if step % args.eval_every == 0 or frac() >= 1.0:
                run_eval(step)
                save(step)
            if frac() >= 1.0:
                break
    emit({"event": "done", "steps": step, "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
    if args.export:
        with ema.applied(), torch.no_grad():
            export_checkpoint(args.student, st.merged(), st.m.cfg, args.export, {
                "run": str(out), "step": step, "mode": "difference", "time": args.time, "skip": st.skip, "tokens": args.tokens, "reuse": st.reuse,
                "mean": st.mean, "group": st.group, "derivative": st.cut, "rows": st.rows, "extra": st.extra_kind if st.extra is not None else False,
                "cap_sd": [round(float(v), 5) for v in st.sd],
                "levers": (f"tokens={args.tokens}" if args.tokens != "all" else "") + (f",depth=skip:{st.skip}" if st.skip else "")})
            if st.extra is not None:
                torch.save(st.extra.state_dict(), pathlib.Path(args.export) / "extra.pt")
        emit({"event": "export", "dir": args.export})


if __name__ == "__main__":
    main()
