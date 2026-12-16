#!/usr/bin/env python
"""D1: distil pi05_droid into a model the fast lane runs faster, against the frozen original (the teacher).

  --mode lora      LoRA adapters (pi05_train/distill.py) on the frozen weights of --towers, trained with the lossy
                   levers below switched on; exported merged (W + s B A), so the fast lane runs them at no cost
  --mode student   a layer-pruned copy: teacher layers --keep-text (Gemma and the action expert together) and
                   --keep-vit (SigLIP), every weight trained (fp32 masters, bf16 compute) except the token embedding

Levers under training, exactly as the fast lane applies them: --tokens pool2 (2x2 means of each camera's SigLIP
tokens at their top-left patches' RoPE positions, pi05_vllm/token_select.pool2; prompt positions unchanged) and
--skip N (depth=skip:N). Deploy the result with the same levers (tokens=pool2,depth=skip:N).

Loss: the teacher's velocity at --points of the 10 points its euler10 trajectory visits, for --samples of each frame's
cached noises (pi05_train/teacher_cache.py; one cache directory per --train directory): MSE on the robot dims, the
first 8 actions weighted 1 and the rest 0.25 (as pi05_train/train_tokens.py). Students add feature terms against an
online teacher pass (no gradient), run under the levers the teacher was trained with (the original: all 512 image
tokens; a distilled --model: its config note's tokens, merge and prop): --kv-weight x the K/V of student layer j
against teacher layer keep_text[j] (every row when both prefixes pool their image tokens or neither does, else
the prompt rows) and --tok-weight x SigLIP's projected image tokens (2x2 means when the student merges inside
SigLIP), each as mean squared error over valid rows relative to the teacher's mean square.
--objective endpoint instead trains for --passes Euler passes (schedule euler<K>): from each picked cached noise, K
passes of the model must land on the teacher's 10-step sample for that noise (same weighted MSE), plus
--energy-weight x the energy distance between the frame's picked samples and all of its cached teacher samples
(first 8 actions, robot dims), which keeps their spread (a single frozen pass only gives the mean).
Eval (step 0 = the levers without training, then every --eval-every steps): the first --eval-frames clean frames of
data/droid101_dev.npz, --eval-samples fixed noises, the trained model's sampler (euler10, or euler<K>) with its
levers against the teacher's full model with euler10 on the same noises: mse, spread ratio, largest mean shift in
seed-std units (R1-style rows), energy distance per frame.
--cache-model: with --model a trained student (say checkpoints/s1, --mode student --keep-text all --keep-vit all),
the caches still hold the original's targets; the K/V and token terms and the eval then compare with --model.

Writes <out>/adapter.pt or <out>/student.pt, <out>/log.jsonl, and with --export DIR a checkpoint directory that
the engine loads (scripts/r1_sample.py --model DIR, bench/ladder.py --model DIR, scripts/calibrate_quant.py).

  scripts/gpu_submit.sh --time 06:00:00 python -m pi05_train.train_distill --mode lora --tokens pool2 --skip 1 \\
      --teacher-cache data/teacher_cache/s8 --max-minutes 240 --out results/train/a1_pool --export checkpoints/a1_pool
  CPU smoke test: --device cpu --dtype float32 --batch 1 --samples 1 --points 1 --steps 2 --eval-frames 1 \\
      --eval-samples 2 --workers 0
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.data import augment_images, collate, eval_frames  # noqa: E402
from pi05_train.distill import (CacheSet, LoRA, TrainSet, export_checkpoint, ffn_importance, ffn_keep_indices,  # noqa: E402
                                ffn_ls_down, ffn_stats, lora_targets, parse_keep, prune_ffn, student_config,
                                student_weights)
from pi05_train.model import Pi05Torch, assemble, pack_prefix  # noqa: E402
from pi05_vllm.lossy import PROP_BIAS  # noqa: E402
from pi05_vllm.sampler import get_schedule  # noqa: E402
from pi05_train.train_tokens import cached_targets, weighted_mse  # noqa: E402

FROZEN = ("prefix_lm.embed_tokens.weight",)  # student mode: never trained (the prompt's token embedding)


def pool2_rows(tok: torch.Tensor, cams: int) -> tuple[torch.Tensor, torch.Tensor]:
    """tok [B, cams * 256, D] -> ([B, cams * 64, D] 2x2 means in fp32, RoPE positions [cams * 64] of the top-left
    patches): pi05_vllm/token_select.pool2 and static_selection("pool2") batched."""
    b, _, d = tok.shape
    x = tok.view(b, cams, 8, 2, 8, 2, d).float().mean(dim=(3, 5)).reshape(b, cams * 64, d).to(tok.dtype)
    return x, pool2_positions(cams, tok.device)


def pool2_positions(cams: int, device) -> torch.Tensor:
    """RoPE positions [cams * 64] of pool2's cells: their top-left patches (also merge=vit:K's tokens)."""
    return torch.tensor([c * 256 + y * 16 + x for c in range(cams) for y in range(0, 16, 2) for x in range(0, 16, 2)],
                        device=device, dtype=torch.float32)


def nmse(s: torch.Tensor, t: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean squared error over valid rows [B, P] relative to the teacher's mean square there."""
    m = valid[..., None].to(torch.float32)
    err = ((s.float() - t.float()).pow(2) * m).sum()
    return err / ((t.float().pow(2) * m).sum() + 1e-12)


class Distilled:
    """The model being trained: the teacher itself with adapters (lora) or a student; forward with its levers."""

    def __init__(self, args, teacher: Pi05Torch, calib_frames=None):
        self.args, self.teacher = args, teacher
        self.mode, self.cams = args.mode, 2
        self.lora, self.masters = None, {}
        # the levers the teacher was trained under: none for the original, its note's for a distilled checkpoint
        tnote = teacher.cfg.get("distilled") or {}
        self.t_lev = {"tokens": tnote.get("tokens", "all"), "merge_vit": tnote.get("merge_vit"),
                      "prop": tnote.get("prop", "none")}
        if args.mode == "lora":
            self.model = teacher
            towers = [t for t in args.towers.split(",") if t]
            self.lora = LoRA(teacher, lora_targets(teacher, towers, args.skip), rank=args.rank, alpha=args.alpha,
                             seed=args.seed)
            self.lora.install(teacher)
            self.grad_vision = "siglip" in towers
        else:
            self.keep_text = parse_keep(args.keep_text, teacher.L)
            self.keep_vit = parse_keep(args.keep_vit, teacher.VL)
            if self.keep_text[-1] != teacher.L - 1:
                raise SystemExit("--keep-text must keep the last layer (its K/V feed the expert's last layer)")
            sw = student_weights(teacher.w, self.keep_text, self.keep_vit)
            note = {"teacher": str(args.model), "mode": "student"}
            if "distilled" in teacher.cfg:  # a student of a student: keep the base's record
                note["teacher_distilled"] = teacher.cfg["distilled"]
            if args.ffn_keep:  # Gemma MLP width pruning: the teacher's most important channels per kept layer
                width = teacher.w["prefix_lm.layers.0.mlp.gate_proj.weight"].shape[0]

                def run(m, item):  # the teacher's prefix under the levers it was trained with
                    imgs, ids, _ = collate([item])
                    self.teacher_features(m, imgs.to(m.device), ids)

                stats = ffn_stats(teacher, calib_frames or [], run, layers=set(self.keep_text),
                                  covariance=args.ffn_ls)
                imp = ffn_importance(teacher, None, stats=stats)
                keep = ffn_keep_indices(imp, self.keep_text, args.ffn_keep, width)
                sw = prune_ffn(sw, {j: keep[t] for j, t in enumerate(self.keep_text)})
                if args.ffn_ls:  # refit the kept down_proj columns to the full MLP output (least squares)
                    for j, t in enumerate(self.keep_text):
                        if t in stats:
                            k = f"prefix_lm.layers.{j}.mlp.down_proj.weight"
                            sw[k] = ffn_ls_down(teacher.w[f"prefix_lm.layers.{t}.mlp.down_proj.weight"],
                                                stats[t]["cov"], keep[t]).to(sw[k].device, sw[k].dtype)
                del stats
                kept = [float(imp[t][keep[t]].sum() / imp[t].sum()) for t in self.keep_text if t in imp]
                note.update(ffn_keep=args.ffn_keep, ffn_ls=bool(args.ffn_ls),
                            ffn_importance_kept=[round(x, 4) for x in kept])
            self.cfg = student_config(teacher.cfg, self.keep_text, self.keep_vit, note)
            if args.ffn_keep:
                self.cfg["text_config"]["intermediate_size"] = args.ffn_keep
            self.model = Pi05Torch(args.model, device=teacher.device, dtype=teacher.dtype, weights=sw, cfg=self.cfg)
            self.masters = {k: v.detach().float().clone().requires_grad_(True) for k, v in self.model.w.items()
                            if k not in FROZEN}
            self.grad_vision = True
        self.exp_bias = None  # set by prefix() with --prop expert|both
        if (args.mode == "student" and args.tok_weight > 0 and self.t_lev["merge_vit"] is not None
                and args.merge_vit is None):
            raise SystemExit("--tok-weight: the teacher averages inside SigLIP, so it has no unpooled tokens to match")

    def parameters(self) -> list[torch.Tensor]:
        return self.lora.parameters() if self.lora is not None else list(self.masters.values())

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def refresh(self) -> None:
        """Student: compute copies of the fp32 masters (differentiable casts when grad is enabled)."""
        if self.masters:
            dt = self.model.dtype
            self.model.w.update({k: m.to(dt) for k, m in self.masters.items()})

    @contextlib.contextmanager
    def teacher_view(self):
        """The teacher as it is: adapters off (lora mode shares the teacher's weights)."""
        saved = self.teacher.lora
        self.teacher.lora = {}
        try:
            yield self.teacher
        finally:
            self.teacher.lora = saved

    def image_tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        b = imgs.shape[0]
        ctx = contextlib.nullcontext() if (self.grad_vision and torch.is_grad_enabled()) else torch.no_grad()
        with ctx:
            tok = self.model.vision(imgs.flatten(0, 1), checkpoint=self.grad_vision, pool_at=self.args.merge_vit)
        return tok.view(b, self.cams * tok.shape[1], -1)

    def prefix(self, imgs: torch.Tensor, ids, checkpoint: bool):
        """(kv, valid, pos0, image tokens before pooling) of the trained model with its levers."""
        tok = self.image_tokens(imgs)
        if self.args.merge_vit is not None:  # pool2's tokens straight out of SigLIP, at pool2's positions
            rows, ipos = tok, pool2_positions(self.cams, tok.device)
        elif self.args.tokens == "pool2":
            rows, ipos = pool2_rows(tok, self.cams)
        else:
            rows = tok
            ipos = torch.arange(self.cams * 256, device=tok.device, dtype=torch.float32)
        img_bias = None
        if self.args.prop != "none":  # lever prop: each pooled token stands for 4 patches
            img_bias = torch.full((rows.shape[1],), PROP_BIAS, device=rows.device)
        h, pos, valid, bias, pos0 = assemble(self.model, rows, ipos, img_bias, ids, self.cams)
        kv = self.model.prefix(h, pos, valid, bias=bias if self.args.prop in ("prefix", "both") else None,
                               skip=self.args.skip, checkpoint=checkpoint)
        self.exp_bias = bias if self.args.prop in ("expert", "both") else None  # for velocity() and sample()
        return kv, valid, pos0, tok

    def teacher_features(self, t, imgs: torch.Tensor, ids):
        """The teacher's prefix under the levers it was trained with (the original: all 512 image tokens; a distilled
        checkpoint: its note's tokens, merge and prop). Returns (kv_t, valid_t, teacher image rows, whether those rows
        have the student's layout, the token reference in the layout of image_tokens(), pos0, the expert's attention
        bias under the teacher's levers)."""
        lev, b, full = self.t_lev, imgs.shape[0], None
        if lev["merge_vit"] is not None:
            rows = t.vision(imgs.flatten(0, 1), pool_at=lev["merge_vit"]).view(b, self.cams * 64, -1)
            ipos = pool2_positions(self.cams, t.device)
        else:
            full = t.vision(imgs.flatten(0, 1)).view(b, self.cams * 256, -1)
            if lev["tokens"] == "pool2":
                rows, ipos = pool2_rows(full, self.cams)
            else:
                rows, ipos = full, torch.arange(self.cams * 256, device=t.device, dtype=torch.float32)
        ib = torch.full((rows.shape[1],), PROP_BIAS, device=t.device) if lev["prop"] != "none" else None
        h, pos, valid, bias, pos0 = assemble(t, rows, ipos, ib, ids, self.cams)
        kv = t.prefix(h, pos, valid, bias=bias if lev["prop"] in ("prefix", "both") else None)
        t_pooled = lev["merge_vit"] is not None or lev["tokens"] == "pool2"
        s_pooled = self.args.merge_vit is not None or self.args.tokens == "pool2"
        if self.args.merge_vit is not None:  # the student's 128 merged tokens: the teacher's 2x2 means
            tok_ref = rows if t_pooled else pool2_rows(full, self.cams)[0]
        else:  # SigLIP's 512 tokens before pooling
            tok_ref = full
        return (kv, valid, rows.shape[1], t_pooled == s_pooled, tok_ref, pos0,
                bias if lev["prop"] in ("expert", "both") else None)

    def state(self) -> dict:
        if self.lora is not None:
            return {"mode": "lora", "lora": self.lora.state_dict()}
        return {"mode": "student", "keep_text": self.keep_text, "keep_vit": self.keep_vit, "config": self.cfg,
                "weights": {k: m.detach().to("cpu", torch.bfloat16) for k, m in self.masters.items()}}

    @torch.no_grad()
    def export(self, out_dir: str, note: dict) -> None:
        if self.lora is not None:
            export_checkpoint(self.args.model, self.lora.merged(self.teacher.w), self.teacher.cfg, out_dir, note)
        else:
            self.refresh()
            export_checkpoint(self.args.model, self.model.w, self.cfg, out_dir, note)


@torch.no_grad()
def online_targets(d: "Distilled", feats, b: int, samples: int, points: int, on_policy: float = 0.0, student=None):
    """(x_sel [B, S*J, H, A], t_sel [B, S*J], v_t), laid out as cached_targets, from the teacher's euler10 trajectories
    from fresh noise on this step's frames (feats: teacher_features() of them). on_policy: the share of the S samples
    whose trajectory follows the trained model instead (student(x, t) -> v); the targets there are still the
    teacher's velocity at the points visited (DAgger-style: the states the trained model reaches)."""
    kv_t, valid_t, pos0_t, bias_t = feats[0], feats[1], feats[5], feats[6]
    sch = get_schedule("euler10")
    m = d.teacher
    x = torch.randn(b, samples, m.horizon, m.action_dim, device=pos0_t.device)
    n_on = int(round(on_policy * samples)) if student is not None else 0
    sel = sorted(torch.randperm(len(sch.times))[:points].tolist())
    xs, vs = [], []
    for k, (tk, hk) in enumerate(zip(sch.times, sch.steps)):
        tt = torch.full((b, samples), float(tk), device=x.device)
        with d.teacher_view() as t:
            v = t.velocity(kv_t, valid_t, pos0_t, x, tt, bias=bias_t).float()
        if k in sel:
            xs.append(x)
            vs.append(v)
        if k == sel[-1]:
            break
        if n_on:
            v = v.clone()
            v[:, :n_on] = student(x[:, :n_on], tt[:, :n_on]).float()
        x = x + hk * v
    t_sel = torch.tensor([sch.times[k] for k in sel], device=x.device).repeat(samples).expand(b, -1)
    return torch.stack(xs, 2).flatten(1, 2), t_sel, torch.stack(vs, 2).flatten(1, 2)


def energy_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per frame: 2 E|X - Y| - E|X - X'| - E|Y - Y'| between sample sets x [B, S, ...] and y [B, T, ...] (flattened
    per sample; distances with a 1e-8 floor inside the root, so the gradient is finite on the diagonal)."""
    xf, yf = x.flatten(2), y.flatten(2)

    def mean_dist(a, b, skip_diag: bool):
        dd = ((a[:, :, None] - b[:, None]).pow(2).sum(-1) + 1e-8).sqrt()
        if not skip_diag:
            return dd.mean(dim=(1, 2))
        n = a.shape[1]
        return (dd.sum(dim=(1, 2)) - dd.diagonal(dim1=1, dim2=2).sum(-1)) / (n * (n - 1))

    return 2 * mean_dist(xf, yf, False) - mean_dist(xf, xf, True) - mean_dist(yf, yf, True)


@torch.no_grad()
def evaluate(d: Distilled, frames, robot: int, samples: int, batch: int = 8, memo: dict | None = None,
             schedule: str = "euler10", ref: Pi05Torch | None = None) -> dict:
    """memo: the reference's chunks per batch, kept across calls (same frames and noises every time). schedule: the
    trained model's sampler (the reference always runs euler10 on all image tokens). ref: the reference model
    (default: the teacher; a chained student passes the original, the model R1 compares with). Also the energy
    distance per frame (first 8 actions, robot dims; 0 for identical distributions), and R1's energy coefficient
    (scripts/dist_gate.py: whitened by the reference's pooled seed std, paired, divided by twice the cross term), whose
    mean R1 caps at 0.03 and 95th percentile at 0.15 (R1 uses other frames and 64 samples)."""
    model = d.model
    memo = {} if memo is None else memo
    acc = {"mse": [], "mean_s": [], "mean_t": [], "var_s": [], "var_t": [], "energy": [], "o8": [], "t8": []}
    gen = torch.Generator(device=model.device).manual_seed(4321)
    d.refresh()
    for i in range(0, len(frames), batch):
        items = frames[i: i + batch]
        imgs, ids, _ = collate(items)
        imgs = imgs.to(model.device)
        eps = torch.randn(len(items), samples, model.horizon, model.action_dim, device=model.device, generator=gen)
        if i not in memo:
            with (contextlib.nullcontext(ref) if ref is not None else d.teacher_view()) as t:
                h, pos, valid, pos0 = pack_prefix(t, imgs, ids)
                memo[i] = t.sample(t.prefix(h, pos, valid), valid, pos0, eps, "euler10")
        target = memo[i]
        kv_s, valid_s, pos0_s, _ = d.prefix(imgs, ids, checkpoint=False)
        out = model.sample(kv_s, valid_s, pos0_s, eps, schedule, bias=d.exp_bias)
        o8, t8 = out[:, :, :8, :robot], target[:, :, :8, :robot]
        acc["energy"].append(energy_distance(o8.float(), t8.float()).cpu())
        acc["mse"].append((o8 - t8).pow(2).mean(dim=(1, 2, 3)).cpu())
        acc["mean_s"].append(o8.mean(1).cpu())
        acc["mean_t"].append(t8.mean(1).cpu())
        acc["var_s"].append(o8.var(1).cpu())
        acc["var_t"].append(t8.var(1).cpu())
        acc["o8"].append(o8.float().cpu())
        acc["t8"].append(t8.float().cpu())
    cat = {k: torch.cat(v) for k, v in acc.items()}
    sd_t = cat["var_t"].mean(dim=(0, 1)).sqrt()
    shift = ((cat["mean_s"] - cat["mean_t"]).mean(dim=(0, 1)) / sd_t).abs()
    ratio = cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t
    per_frame = (cat["mean_s"] - cat["mean_t"]).abs().div(sd_t).amax(dim=(1, 2))
    coef = energy_coefficient(cat["o8"], cat["t8"])
    return {"mse": float(cat["mse"].mean()), "spread": float(ratio.mean()), "spread_min_dim": float(ratio.min()),
            "shift_max": float(shift.max()), "shift_argmax": int(shift.argmax()),
            "frame_shift_p95": float(per_frame.quantile(0.95)), "energy": float(cat["energy"].mean()),
            "energy_p95": float(cat["energy"].quantile(0.95)), "e_coef": float(coef.mean()),
            "e_coef_p95": float(coef.quantile(0.95))}


def energy_coefficient(cand: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """R1's per-frame energy coefficient (scripts/dist_gate.py per_frame, paired): cand and ref [F, S, H, D] share
    their noises sample by sample; both are whitened by ref's pooled within-frame std per dimension, then
    (2 cross - within_ref - within_cand) / (2 cross) over off-diagonal pairs: 0 for the same law, 1 for disjoint."""
    sigma = ref.var(dim=1).mean(dim=(0, 1)).sqrt()  # [D] (var is unbiased, as R1's ddof=1)
    xc, xr = (cand / sigma).flatten(2).double(), (ref / sigma).flatten(2).double()
    off = ~torch.eye(xr.shape[1], dtype=torch.bool)
    within_r = torch.cdist(xr, xr)[:, off].mean(1)
    within_c = torch.cdist(xc, xc)[:, off].mean(1)
    cross = torch.cdist(xc, xr)[:, off].mean(1)
    return ((2 * cross - within_r - within_c) / (2 * cross).clamp_min(1e-12)).float()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("lora", "student"), required=True)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"), help="the teacher")
    p.add_argument("--train", default=str(ROOT / "data/droid_train"), help="comma-separated directories")
    p.add_argument("--teacher-cache", default="",
                   help="comma-separated, one per --train directory (needed unless --targets online)")
    p.add_argument("--targets", default="cache", choices=("cache", "online"),
                   help="velocity objective: the teacher cache's trajectories (8 fixed noises per clean frame), or "
                        "the teacher's euler10 trajectories from fresh noise on each step's frames (after --augment)")
    p.add_argument("--augment", type=float, default=0.0,
                   help="share of frames augmented as openpi trains pi0.5 (exterior camera: 95%% crop, resize, "
                        "rotation within 5 degrees; every camera: brightness, contrast, saturation); needs "
                        "--targets online")
    p.add_argument("--on-policy", type=float, default=0.0,
                   help="--targets online: share of each frame's samples whose points follow the trained model's "
                        "own euler10 trajectory (no gradient through it); the targets stay the teacher's velocity")
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--tokens", default="all", choices=("all", "pool2"))
    p.add_argument("--skip", type=int, default=0, help="depth=skip:N under training")
    p.add_argument("--merge-vit", type=int, default=None,
                   help="merge=vit:K under training (needs --tokens pool2): SigLIP averages 2x2 patches before its "
                        "layer K (the trained model's own index)")
    p.add_argument("--towers", default="prefix,expert", help="lora: adapters on prefix, expert, siglip")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=None, help="lora scale alpha / rank (default alpha = rank)")
    p.add_argument("--keep-text", default="every:2", help="student: Gemma + expert layers kept (list, every:K)")
    p.add_argument("--keep-vit", default="every:2", help="student: SigLIP layers kept")
    p.add_argument("--ffn-keep", type=int, default=0,
                   help="student: Gemma MLP channels kept per layer (of 16384), the teacher's most important ones "
                        "(mean |activation| x down_proj column norm on --ffn-calib frames); 0 keeps all")
    p.add_argument("--ffn-calib", type=int, default=64, help="training frames for --ffn-keep's importance")
    p.add_argument("--ffn-ls", action="store_true",
                   help="with --ffn-keep: refit the kept down_proj columns so each pruned MLP reproduces the full one in the least-squares sense over the --ffn-calib frames (rows of the teacher under its own levers)")
    p.add_argument("--kv-weight", type=float, default=1.0, help="student: K/V feature loss weight")
    p.add_argument("--tok-weight", type=float, default=1.0, help="student: image-token feature loss weight")
    p.add_argument("--objective", default="velocity", choices=("velocity", "endpoint"),
                   help="velocity: the teacher's velocities at points of its 10-step paths (any sampler later); "
                        "endpoint: --passes Euler passes (schedule euler<K>) from the cached noises onto the "
                        "teacher's 10-step samples for the same noises (deploy with schedule=euler<K>)")
    p.add_argument("--passes", type=int, default=1, help="endpoint: expert passes (1 or 2)")
    p.add_argument("--energy-weight", type=float, default=0.0,
                   help="endpoint: weight of the energy distance between each frame's samples and its 8 cached "
                        "teacher samples (first 8 actions, robot dims), against collapse toward the mean")
    p.add_argument("--cache-model", default=None,
                   help="checkpoint the teacher caches were built with (default --model): lets --model be a trained "
                        "student that keeps learning the original's targets; the feature terms and the eval's "
                        "reference stay --model")
    p.add_argument("--prop", default="none", choices=("none", "prefix", "expert", "both"),
                   help="lever prop (with --tokens pool2): +log 4 on the pooled image tokens' attention logits in "
                        "Gemma (prefix), in the expert (expert) or both; deploy with prop=<the same>")
    p.add_argument("--resume", default=None,
                   help="continue from a student.pt (--mode student, same layers and pruning) or adapter.pt (--mode "
                        "lora, same targets and rank) this trainer saved: its weights replace the initial ones, and "
                        "the step count, the --max-minutes budget and the learning-rate schedule continue from the "
                        "save, with a fresh optimizer (200 steps of warmup again); scripts/modal_app.py adds it when "
                        "Modal reruns a preempted training step")
    p.add_argument("--export-only", action="store_true",
                   help="with --resume: no training; evaluate the saved weights on the dev frames and --export them")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--points", type=int, default=3)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (lora), 3e-5 (student)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-frames", type=int, default=128)
    p.add_argument("--eval-samples", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0, help="stop training after this long (0: --steps only)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--export", default=None, help="write a checkpoint directory here at the end")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.lr is None:
        args.lr = 2e-4 if args.mode == "lora" else 3e-5
    if not 1 <= args.passes <= 4:
        raise SystemExit("--passes must be 1..4")
    if args.energy_weight > 0 and args.objective != "endpoint":
        raise SystemExit("--energy-weight needs --objective endpoint")
    if args.prop != "none" and args.tokens != "pool2":
        raise SystemExit("--prop needs --tokens pool2 (it biases the pooled image tokens)")
    if args.merge_vit is not None and args.tokens != "pool2":
        raise SystemExit("--merge-vit needs --tokens pool2 (its tokens have pool2's layout)")
    if args.resume and args.mode not in ("student", "lora"):
        raise SystemExit("--resume supports --mode student and --mode lora")
    if args.export_only and not args.resume:
        raise SystemExit("--export-only needs --resume")
    if args.targets == "online":
        if args.objective != "velocity":
            raise SystemExit("--targets online needs --objective velocity")
        if args.cache_model and pathlib.Path(args.cache_model).resolve() != pathlib.Path(args.model).resolve():
            raise SystemExit("--targets online takes the targets from --model: it must be the original")
    elif args.augment > 0 or args.on_policy > 0:
        raise SystemExit("--augment and --on-policy need --targets online (the cache has clean frames only)")
    elif not args.teacher_cache:
        raise SystemExit("--teacher-cache is required unless --targets online")

    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")

    def emit(rec):
        rec["time"] = time.strftime("%H:%M:%S")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    t0 = time.time()
    teacher = Pi05Torch(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    robot = int(teacher.cfg.get("robot_action_dim", 8))
    train = TrainSet([d for d in args.train.split(",") if d], args.model)
    cache, data = None, train
    if args.targets == "cache":
        cache = CacheSet([d for d in args.teacher_cache.split(",") if d], train, args.cache_model or args.model)
        if args.samples > cache.samples:
            raise SystemExit(f"--samples {args.samples} > the caches' {cache.samples} noises per frame")
        usable = cache.usable_indices()
        data = train if len(usable) == len(train) else torch.utils.data.Subset(train, usable)
    dev_set = eval_frames(args.dev, args.model, args.eval_frames)  # droid101 or LIBERO frames
    dev = [dev_set[i] for i in range(len(dev_set))]
    calib = None
    if args.ffn_keep:  # training frames spread over the set (the dev frames stay for evaluation)
        calib = [data[int(i)] for i in torch.linspace(0, len(data) - 1, args.ffn_calib).round().long()]
    if args.ffn_keep and args.mode != "student":
        raise SystemExit("--ffn-keep needs --mode student (the pruned weights are trained)")
    d = Distilled(args, teacher, calib)
    start_step, train_s0 = 0, 0.0
    if args.resume and args.mode == "lora":  # saved adapters with the same targets and rank
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        ab = st.get("lora", {}).get("ab", {})
        if st.get("mode") != "lora" or st["lora"]["rank"] != d.lora.rank or set(ab) != set(d.lora.ab):
            raise SystemExit(f"--resume {args.resume}: not adapters of this run's targets and rank {d.lora.rank}")
        with torch.no_grad():
            for n, (a, b) in d.lora.ab.items():
                a.copy_(ab[n][0].to(a.device, a.dtype))
                b.copy_(ab[n][1].to(b.device, b.dtype))
        start_step, train_s0 = int(st.get("step", 0)), float(st.get("train_s", 0.0))
        del st
    elif args.resume:  # a saved student of this shape: its weights (bf16 as saved) become the fp32 masters
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        if st.get("mode") != "student" or st["keep_text"] != d.keep_text or st["keep_vit"] != d.keep_vit:
            raise SystemExit(f"--resume {args.resume}: saved for other layers ({st.get('keep_text')}, "
                             f"{st.get('keep_vit')}) than {d.keep_text}, {d.keep_vit}")
        odd = sorted(set(d.masters) ^ set(st["weights"]))
        odd += sorted(k for k in d.masters if k in st["weights"] and st["weights"][k].shape != d.masters[k].shape)
        if odd:
            raise SystemExit(f"--resume {args.resume}: weights differ from this student's: {odd[:5]}")
        with torch.no_grad():
            for k, m in d.masters.items():
                m.copy_(st["weights"][k].to(m.device, m.dtype))
        start_step, train_s0 = int(st.get("step", 0)), float(st.get("train_s", 0.0))
        del st
    feat = args.mode == "student" and (args.kv_weight > 0 or args.tok_weight > 0)
    emit({"event": "start", "mode": args.mode, "train_frames": len(data), "dev_frames": len(dev),
          "trainable_params": d.num_params(), "load_s": round(time.time() - t0, 1), "args": vars(args)})
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers > 0 else None)
    params = d.parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    clock = {"start": None}

    def lr_factor(s: int) -> float:
        """Warmup, then cosine to zero at --steps or, if sooner, at --max-minutes of training. s counts this
        process's steps: a resumed run continues the schedule from its step and training time (the clock starts
        train_s0 back) and warms its fresh optimizer up again."""
        frac = min(start_step + s, args.steps) / args.steps
        if args.max_minutes and clock["start"] is not None:
            frac = max(frac, (time.time() - clock["start"]) / (60 * args.max_minutes))
        return min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    # the trained model's sampler: openpi's 10 steps (velocity objective), or the K-pass Euler grid it learns
    flow = get_schedule("euler10" if args.objective == "velocity" else f"euler{args.passes}")

    memo: dict = {}
    # a chained student (--model is a trained student): evaluate against the original, as R1 does, not against the
    # intermediate teacher on all image tokens; the original only fills the memo at step 0, then is freed
    ref = {"model": None}
    if args.cache_model and pathlib.Path(args.cache_model).resolve() != pathlib.Path(args.model).resolve():
        ref["model"] = Pi05Torch(args.cache_model, device=args.device, dtype=getattr(torch, args.dtype))

    def run_eval(step):
        r = evaluate(d, dev, robot, args.eval_samples, memo=memo, schedule=flow.name, ref=ref["model"])
        emit({"event": "eval", "step": step, **r})

    def save(step):  # atomic: a probe may read the checkpoint while training goes on
        path = out / ("adapter.pt" if args.mode == "lora" else "student.pt")
        torch.save({**d.state(), "args": vars(args), "step": step, "teacher": args.model,
                    "train_s": time.time() - t_start}, path.with_name(path.name + ".tmp"))
        os.replace(path.with_name(path.name + ".tmp"), path)

    run_eval(start_step)
    if ref["model"] is not None:  # the memo now holds every batch's reference chunks
        ref["model"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    step, t_start, seen, stop = start_step, time.time() - train_s0, 0, args.export_only
    clock["start"], t_run = t_start, time.time()
    zero = torch.zeros((), device=teacher.device)
    while not stop:
        for imgs, ids, metas in loader:
            imgs = imgs.to(teacher.device, non_blocking=True)
            if args.augment > 0:  # the student and the teacher see the same augmented frames
                imgs = augment_images(imgs, args.augment)
            b = len(ids)
            d.refresh()
            kv, valid, pos0, tok = d.prefix(imgs, ids, checkpoint=True)
            loss_e = zero
            tf = None
            if feat or args.targets == "online":  # the teacher's prefix under its own levers (no gradient)
                with torch.no_grad(), d.teacher_view() as t:
                    tf = d.teacher_features(t, imgs, ids)
            if args.objective == "velocity":
                if args.targets == "online":
                    x_sel, t_sel, v_t = online_targets(
                        d, tf, b, args.samples, args.points, args.on_policy,
                        lambda x, tt: d.model.velocity(kv, valid, pos0, x, tt, bias=d.exp_bias))
                else:
                    x_sel, t_sel, v_t = cached_targets(cache, [m["n"] for m in metas], args.samples, args.points,
                                                       teacher.device)
                v_s = d.model.velocity(kv, valid, pos0, x_sel, t_sel, bias=d.exp_bias)
                loss_v = weighted_mse(v_s, v_t, robot)
            else:  # endpoint: K Euler passes from the cached noises onto the teacher's 10-step samples
                pts, _, fin = cache.trajectory([m["n"] for m in metas])
                pick = torch.randperm(cache.samples)[: args.samples]
                x = pts[:, pick, 0].to(teacher.device, non_blocking=True)
                x0_t = fin[:, pick].to(teacher.device, non_blocking=True)
                for tk, hk in zip(flow.times, flow.steps):
                    x = x + hk * d.model.velocity(kv, valid, pos0, x, torch.full(x.shape[:2], tk, device=x.device),
                                                  bias=d.exp_bias)
                loss_v = weighted_mse(x, x0_t, robot)
                if args.energy_weight > 0:  # against all of the frame's cached teacher samples
                    y = fin.to(teacher.device, non_blocking=True)
                    loss_e = energy_distance(x[:, :, :8, :robot].float(), y[:, :, :8, :robot].float()).mean()
            loss_kv, loss_tok = zero, zero
            if feat:
                kv_t, valid_t, ni_t, same_rows, tok_ref = tf[:5]
                if args.kv_weight > 0:
                    ni_s = valid.shape[1] - (valid_t.shape[1] - ni_t)  # the student's image rows
                    terms = []
                    for j, m in enumerate(d.keep_text):
                        if same_rows:  # both pooled or both not: every row
                            terms += [nmse(kv[j][0], kv_t[m][0], valid_t), nmse(kv[j][1], kv_t[m][1], valid_t)]
                        else:  # the prompt rows only (the image rows differ)
                            vt = valid_t[:, ni_t:]
                            terms += [nmse(kv[j][0][:, ni_s:], kv_t[m][0][:, ni_t:], vt),
                                      nmse(kv[j][1][:, ni_s:], kv_t[m][1][:, ni_t:], vt)]
                    loss_kv = torch.stack(terms).mean()
                if args.tok_weight > 0:  # merged: against the teacher's 2x2 means (the same 128 cells)
                    loss_tok = nmse(tok, tok_ref, torch.ones(tok.shape[:2], dtype=torch.bool, device=tok.device))
            loss = loss_v + args.kv_weight * loss_kv + args.tok_weight * loss_tok + args.energy_weight * loss_e
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += b
            if step % 50 == 0 or step <= 2:
                emit({"event": "train", "step": step, "loss_v": float(loss_v.detach()), "loss_e": float(loss_e.detach()),
                      "loss_kv": float(loss_kv.detach()),
                      "loss_tok": float(loss_tok.detach()), "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                      "frames_per_s": round(seen / (time.time() - t_run), 2)})
            over = args.max_minutes and time.time() - t_start > 60 * args.max_minutes
            if step % args.eval_every == 0 or step >= args.steps or over:
                run_eval(step)
                save(step)
            if step >= args.steps or over:
                stop = True
                break
    emit({"event": "done", "steps": step, "minutes": round((time.time() - t_start) / 60, 1),
          "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None})
    if args.export:
        lev = [f"tokens={args.tokens}"] if args.tokens != "all" else []
        lev += [f"merge=vit:{args.merge_vit}"] if args.merge_vit is not None else []
        lev += [f"prop={args.prop}"] if args.prop != "none" else []
        lev += [f"depth=skip:{args.skip}"] if args.skip else []
        lev += [f"schedule=euler{args.passes}"] if args.objective == "endpoint" else []
        d.export(args.export, {"run": str(out), "step": step, "tokens": args.tokens, "skip": args.skip,
                               "merge_vit": args.merge_vit, "prop": args.prop, "objective": args.objective,
                               "passes": args.passes if args.objective == "endpoint" else None,
                               "energy_weight": args.energy_weight, "mode": args.mode,
                               "levers": ",".join(lev)})  # the LossyConfig it was trained for
        emit({"event": "export", "dir": args.export})



if __name__ == "__main__":
    main()
