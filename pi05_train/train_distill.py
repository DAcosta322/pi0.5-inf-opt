#!/usr/bin/env python
"""D1: distil pi05_droid into a model the fast lane runs faster, against the frozen original (the teacher).

  --mode lora      LoRA adapters (pi05_train/distill.py) on the frozen weights of --towers, trained with the lossy
                   levers below switched on; exported merged (W + s B A), so the fast lane runs them at no cost
  --mode student   a layer-pruned copy: teacher layers --keep-text (Gemma and the action expert together) and
                   --keep-vit (SigLIP), every weight trained (fp32 masters, bf16 compute) except the token embedding

Levers under training, exactly as the fast lane applies them: --tokens pool2 (2x2 means of each camera's SigLIP
tokens at their top-left patches' RoPE positions, pi05_vllm/token_select.pool2; prompt positions unchanged),
--patches letterbox (SigLIP sees only the 160 content patches per camera, patch rows 3-12 of 180x320 frames resized
with padding, at their own RoPE positions, pi05_vllm/lossy.py LETTERBOX_ROWS), --vit-drop A:B (vitdrop=A:B: SigLIP
layers A..B-1 do not run), --vit-par A:K (vitpar=A:K: SigLIP layers from A on side by side in groups of K) --skip N (depth=skip:N) and --kv-only A.B.C (depth=kv:A.B.C). Deploy the
result with the same levers (tokens=pool2,depth=skip:N; patches=letterbox,depth=skip:N).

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
(first 8 actions, robot dims), which keeps their spread (a single frozen pass only gives the mean). With --targets
online the noises are fresh (--teacher-samples per frame) and the teacher samples from them on the step's frames,
after --augment (since 2026-12-17).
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

from pi05_train.data import (  # noqa: E402
    augment_images,
    augment_images_multicam,
    augment_images_r1_perturb,
    collate,
    eval_frames,
)
from pi05_train.distill import (CacheSet, LoRA, TrainSet, export_checkpoint, ffn_importance, ffn_keep_indices,  # noqa: E402
                                ffn_ls_down, ffn_stats, lora_targets, parse_keep, prune_ffn, student_config,
                                student_weights)
from pi05_train.model import Pi05Torch, assemble, pack_prefix  # noqa: E402
from pi05_vllm.lossy import LETTERBOX_ROWS, LossyConfig  # noqa: E402
from pi05_vllm.sampler import get_schedule  # noqa: E402
from pi05_vllm.token_select import asym192_pool, merged_image_positions, merged_key_bias_tiers  # noqa: E402
from pi05_vllm.treewy import TreeWY64Rotator, is_folded_norm_key, prefold_checkpoint_for_treewy  # noqa: E402
from pi05_train.train_tokens import cached_targets, weighted_mse  # noqa: E402

FROZEN = ("prefix_lm.embed_tokens.weight",)  # student mode: never trained (the prompt's token embedding)

# 2x+ student architecture preset: 10L Gemma/Expert + 14L SigLIP (keeps first 3 pre-merge SigLIP & boundary Gemma).
FAST2X_KEEP_TEXT = "0,1,3,5,8,11,14,15,16,17"
FAST2X_KEEP_VIT = "0,1,2,4,6,9,12,15,18,21,23,24,25,26"
# 3x+ student architecture preset: 8L Gemma/Expert + 10L SigLIP (exact subset of FAST2X for progressive warm-start)
# paired with --ffn-keep 8192 --ffn-ls (50% Gemma MLP width pruning).
FAST3X_KEEP_TEXT = "0,1,5,8,14,15,16,17"
FAST3X_KEEP_VIT = "0,1,4,6,12,15,21,24,25,26"
# 3x+ high-wrist-precision preset: 9L Gemma/Expert + 12L SigLIP (keeps all 3 pre-merge SigLIP layers for asym192
# merge=vit:3; exact subset of FAST2X for progressive warm-start from checkpoints/{libero,droid}_fast2x_s1)
# paired with --ffn-keep 8192 --ffn-ls.
FAST3X_ASYM_KEEP_TEXT = "0,1,3,5,8,14,15,16,17"
FAST3X_ASYM_KEEP_VIT = "0,1,2,4,6,9,12,15,18,21,24,26"
# 5x+ Phase-3 speed-frontier presets (exact subsets of FAST3X_ASYM for progressive warm-start from libero/droid_fast3x)
# paired with --ffn-keep 6144 --ffn-ls:
# - fast5x_asym (7L/11L) & fast5x_8l_asym (8L/11L): preserve tokens=asym192 merge=vit:3 (16x8 wrist detail)
# - fast5x (7L/10L) & fast5x_8l (8L/10L): experimental two-stage tokens=hier128 merge=vit:2
FAST5X_KEEP_TEXT = "0,1,5,14,15,16,17"
FAST5X_8L_KEEP_TEXT = "0,1,3,5,14,15,16,17"
FAST5X_KEEP_VIT = "0,1,2,4,6,9,12,15,21,26"
FAST5X_ASYM_KEEP_VIT = "0,1,2,4,6,9,12,15,18,21,26"
# Strict R1 2x+ DROID fast tracks:
# - droid_r1_2x (primary): 18L Gemma/Expert at full FFN=16384 (zero Expert pruning, zero FFN pruning) with selective
#   K/V-only middle/tail Gemma layers (`depth=kv:4.6.8.10.12.14.15.16`: 9 full + 9 KV-only) + 16L SigLIP (`asym192`,
#   `merge=vit:4`, `prop=both`), warm-started from `checkpoints/a14_s2`.
# - droid_r1_2x_14l (preflight backup): 14L Gemma/Expert (FFN=8192, `depth=skip:2`) + 15L SigLIP (`asym192`, `merge=vit:3`).
DROID_R1_2X_KEEP_TEXT = "all"
DROID_R1_2X_KEEP_VIT = "0,1,2,3,5,7,9,11,13,15,17,19,21,23,25,26"
DROID_R1_2X_KV_ONLY = "4.6.8.10.12.14.15.16"
DROID_R1_2X_14L_KEEP_TEXT = "0,1,2,3,5,7,9,11,12,13,14,15,16,17"
DROID_R1_2X_14L_KEEP_VIT = "0,1,2,4,6,8,10,12,14,16,18,20,22,24,26"


def _weighted_mse_dim(
    pred: torch.Tensor,
    target: torch.Tensor,
    robot: int,
    dim_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """weighted_mse with optional per-robot-dimension whitening weights `dim_w [robot]` (mean 1.0)."""
    if dim_w is None:
        return weighted_mse(pred, target, robot)
    w_t = torch.full((pred.shape[-2],), 0.25, device=pred.device, dtype=torch.float32)
    w_t[:8] = 1.0
    sq = (pred[..., :robot].float() - target[..., :robot].float()).pow(2) * dim_w.to(pred.device, torch.float32)
    return (sq.mean(-1) * w_t).sum(-1).mean() / w_t.sum()


def merged_image_bias(tokens_mode: str, cams: int, device) -> torch.Tensor:
    """Per-token proportional attention bias vector for `pool2` (+log 4) or `asym192` (+log 4 ext, +log 2 wrist)."""
    (n1, b1), (n2, b2) = merged_key_bias_tiers(tokens_mode, cams)
    if n2 > 0:
        out = torch.empty(n2, device=device, dtype=torch.float32)
        out[:n1] = b1
        out[n1:n2] = b2
        return out
    return torch.full((n1,), b1, device=device, dtype=torch.float32)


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


def letterbox_patches(device) -> torch.Tensor:
    """The patches SigLIP sees under patches=letterbox, per camera (long [160]): rows LETTERBOX_ROWS of the 16x16 grid."""
    r0, r1 = LETTERBOX_ROWS
    return torch.arange(r0 * 16, r1 * 16, device=device)


def letterbox_positions(cams: int, device) -> torch.Tensor:
    """RoPE positions [cams * 160] of the letterbox patches: 256 * camera + patch, as the fast lane's enc_pos."""
    kept = letterbox_patches(device).float()
    return torch.cat([256.0 * c + kept for c in range(cams)])


class Distilled:
    """The model being trained: the teacher itself with adapters (lora) or a student; forward with its levers."""

    def __init__(self, args, teacher: Pi05Torch, calib_frames=None):
        self.args, self.teacher = args, teacher
        self.mode, self.cams = args.mode, 2
        self.lora, self.masters, self.rotator = None, {}, None
        # the levers the teacher was trained under: none for the original, its note's for a distilled checkpoint
        tnote = teacher.cfg.get("distilled") or {}
        self.t_lev = {"tokens": tnote.get("tokens", "all"), "merge_vit": tnote.get("merge_vit"),
                      "prop": tnote.get("prop", "none")}
        if tnote.get("vitdrop", "none") != "none":
            raise SystemExit(f"the teacher was trained with vitdrop={tnote['vitdrop']}: not supported as a teacher")
        if tnote.get("vitpar", "none") != "none":
            raise SystemExit(f"the teacher was trained with vitpar={tnote['vitpar']}: not supported as a teacher")
        self.vit_drop = LossyConfig.parse(f"vitdrop={args.vit_drop}").vit_dropped
        self.vit_par = LossyConfig.parse(f"vitpar={args.vit_par}").vit_par
        if tnote.get("kv_only", "none") != "none":
            raise SystemExit(f"the teacher was trained with depth=kv:{tnote['kv_only']}: not supported as a teacher")
        n_student_l = teacher.L if args.mode == "lora" else len(parse_keep(args.keep_text, teacher.L))
        self.kv_only = frozenset() if args.kv_only == "none" else \
            LossyConfig.parse(f"depth=kv:{args.kv_only}").kv_only_layers(n_student_l)
        if tnote.get("patches", "all") != "all":
            raise SystemExit(f"the teacher was trained with patches={tnote['patches']}: not supported as a teacher")
        if args.mode == "lora":
            self.model = teacher
            towers = [t for t in args.towers.split(",") if t]
            self.lora = LoRA(teacher, lora_targets(teacher, towers, args.skip, self.kv_only), rank=args.rank, alpha=args.alpha,
                             seed=args.seed)
            self.lora.install(teacher)
            self.grad_vision = "siglip" in towers
        else:
            self.keep_text = parse_keep(args.keep_text, teacher.L)
            self.keep_vit = parse_keep(args.keep_vit, teacher.VL)
            if self.keep_text[-1] != teacher.L - 1:
                raise SystemExit("--keep-text must keep the last layer (its K/V feed the expert's last layer)")
            init_m = None
            init_note: dict = {}
            src_kt = list(self.keep_text)
            if args.init_weights:
                init_m = Pi05Torch(args.init_weights, device=teacher.device, dtype=teacher.dtype)
                init_note = dict(init_m.cfg.get("distilled") or {})
                if init_m.L == len(self.keep_text) and init_m.VL == len(self.keep_vit):
                    sw = dict(init_m.w)
                    src_kt = list(range(init_m.L))
                elif init_m.L == teacher.L and init_m.VL == teacher.VL:
                    sw = student_weights(init_m.w, self.keep_text, self.keep_vit)
                    src_kt = list(self.keep_text)
                else:
                    inote = init_m.cfg.get("distilled") or {}
                    init_kt = inote.get("keep_text")
                    init_kv = inote.get("keep_vit")
                    if (
                        init_kt is not None
                        and init_kv is not None
                        and set(self.keep_text).issubset(init_kt)
                        and set(self.keep_vit).issubset(init_kv)
                    ):
                        rel_kt = [init_kt.index(t) for t in self.keep_text]
                        rel_kv = [init_kv.index(v) for v in self.keep_vit]
                        sw = student_weights(init_m.w, rel_kt, rel_kv)
                        src_kt = rel_kt
                    else:
                        raise SystemExit(
                            f"--init-weights {args.init_weights} has (L={init_m.L}, VL={init_m.VL}, "
                            f"keep_text={init_kt}, keep_vit={init_kv}), matching neither student "
                            f"({len(self.keep_text)}, {len(self.keep_vit)}), teacher ({teacher.L}, {teacher.VL}), "
                            f"nor a superset of keep_text/keep_vit"
                        )
            else:
                sw = student_weights(teacher.w, self.keep_text, self.keep_vit)
            note = {"teacher": str(args.model), "mode": "student"}
            if args.init_weights:
                note["init_weights"] = str(args.init_weights)
            if args.qat_recipe:
                note["qat_recipe"] = str(args.qat_recipe)
            if "distilled" in teacher.cfg:  # a student of a student: keep the base's record
                note["teacher_distilled"] = teacher.cfg["distilled"]
            if args.ffn_keep:  # Gemma MLP width pruning: most important channels of the source weights per kept layer
                cur_width = sw["prefix_lm.layers.0.mlp.gate_proj.weight"].shape[0]
                if cur_width == args.ffn_keep:
                    note.update(ffn_keep=args.ffn_keep, ffn_ls=bool(args.ffn_ls))
                else:
                    src_m = init_m if init_m is not None else teacher
                    if init_m is not None:
                        from pi05_train.train_sampler import encode_student_prefix

                        inote = init_m.cfg.get("distilled") or {}
                        i_tok = inote.get("tokens", "all")
                        i_mv = inote.get("merge_vit")
                        i_prop = inote.get("prop", "none")
                        i_patches = inote.get("patches", args.patches)

                        def run(m, item):  # init_m's prefix under its own levers (skip=0 so all non-last MLPs fire)
                            imgs, ids, _ = collate([item])
                            encode_student_prefix(
                                m, imgs.to(m.device), ids,
                                tokens=i_tok, patches=i_patches, merge_vit=i_mv, prop=i_prop, skip=0,
                            )
                    else:
                        def run(m, item):  # the teacher's prefix under the levers it was trained with
                            imgs, ids, _ = collate([item])
                            self.teacher_features(m, imgs.to(m.device), ids)

                    stats = ffn_stats(src_m, calib_frames or [], run, layers=set(src_kt), covariance=args.ffn_ls)
                    imp = ffn_importance(src_m, None, stats=stats)
                    keep = ffn_keep_indices(imp, src_kt, args.ffn_keep, cur_width)
                    sw = prune_ffn(sw, {j: keep[t] for j, t in enumerate(src_kt)})
                    if args.ffn_ls:  # refit the kept down_proj columns to src_m's own full MLP output (least squares)
                        for j, t in enumerate(src_kt):
                            if t in stats:
                                k = f"prefix_lm.layers.{j}.mlp.down_proj.weight"
                                sw[k] = ffn_ls_down(src_m.w[f"prefix_lm.layers.{t}.mlp.down_proj.weight"],
                                                    stats[t]["cov"], keep[t]).to(sw[k].device, sw[k].dtype)
                    del stats
                    kept = [float(imp[t][keep[t]].sum() / imp[t].sum()) for t in src_kt if t in imp]
                    note.update(ffn_keep=args.ffn_keep, ffn_ls=bool(args.ffn_ls),
                                ffn_importance_kept=[round(x, 4) for x in kept])
            if init_m is not None:
                del init_m
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            had_signs = None
            use_treewy = bool(getattr(args, "treewy", False))
            if use_treewy:
                already_folded = bool((init_note if args.init_weights else tnote).get("treewy_folded"))
                sw, had_signs = prefold_checkpoint_for_treewy(
                    sw,
                    already_folded=already_folded,
                    fold_vit=not args.freeze_vision,
                    hadamard_prefix=not args.freeze_vision,
                    hadamard_seed=int(getattr(args, "seed", 0)),
                    dtype=torch.float32,
                )
                note["treewy_folded"] = True
            self.cfg = student_config(teacher.cfg, self.keep_text, self.keep_vit, note)
            if args.ffn_keep:
                self.cfg["text_config"]["intermediate_size"] = args.ffn_keep
            self.model = Pi05Torch(args.model, device=teacher.device, dtype=teacher.dtype, weights=sw, cfg=self.cfg)
            self.grad_vision = not args.freeze_vision
            skip_prefixes = ("vision_tower.", "multi_modal_projector.") if args.freeze_vision else ()
            self.masters = {
                k: v.detach().float().clone().requires_grad_(True)
                for k, v in self.model.w.items()
                if k not in FROZEN
                and not k.startswith(skip_prefixes)
                and not (use_treewy and is_folded_norm_key(k))
            }
            self._frozen_clean = {k: v.detach().clone() for k, v in self.model.w.items() if k not in self.masters}
            if use_treewy:
                import types

                tc = self.cfg["text_config"]
                vc = self.cfg["vision_config"]
                self.rotator = TreeWY64Rotator(
                    self.model.L,
                    self.model.VL,
                    d_prefix=int(tc["hidden_size"]),
                    d_vit=int(vc["hidden_size"]),
                    head_dim=int(tc["head_dim"]),
                    num_heads=int(tc["num_attention_heads"]),
                    ffn_width=int(tc["intermediate_size"]),
                    rotate_prefix=not args.freeze_vision,
                    rotate_vit=not args.freeze_vision,
                    rotate_vo=True,
                    scale_mlp=True,
                    hadamard_signs_pre=had_signs,
                    seed=int(getattr(args, "seed", 0)),
                    device=teacher.device,
                )
                if self.rotator.v_pre is not None:
                    rot = self.rotator

                    def _rot_text(m_self, ids: torch.Tensor) -> torch.Tensor:
                        return rot.rotate_text_embeddings(Pi05Torch.text(m_self, ids))

                    self.model.text = types.MethodType(_rot_text, self.model)
            self.qat_w: list[tuple[list[str], str]] = []
            self._qat_keys: set[str] = set()
            if args.qat_recipe:
                self._setup_qat(args.qat_recipe)
        self.exp_bias = None  # set by prefix() with --prop expert|both
        if (args.mode == "student" and args.tok_weight > 0 and self.t_lev["merge_vit"] is not None
                and args.merge_vit is None):
            raise SystemExit("--tok-weight: the teacher averages inside SigLIP, so it has no unpooled tokens to match")

    def _setup_qat(self, recipe_name: str) -> None:
        """Install exact straight-through weight & activation fake-quantization for `recipe_name`."""
        import types
        from pi05_train.fakequant import _config, _parts
        from pi05_vllm import quant_apply as qa
        from pi05_vllm.quant_formats import act_fake_quant, fake_quant

        if recipe_name not in qa.RECIPES:
            raise SystemExit(f"--qat-recipe: unknown recipe {recipe_name!r}")
        rec = qa.RECIPES[recipe_name]
        cfg_ns = _config(self.model.cfg)
        dt = self.model.dtype
        for cls, (fmt, _) in rec["weights"].items():
            for _, path in qa.target_modules(cfg_ns, [cls]):
                keys = [k for k in _parts(path + ".weight") if k in self.model.w]
                if not keys:
                    continue
                if all(k in self.masters for k in keys):
                    self.qat_w.append((keys, fmt))
                    self._qat_keys.update(keys)
                else:  # frozen weights (e.g. SigLIP under --freeze-vision): quantize once statically
                    with torch.no_grad():
                        cat = torch.cat([self.model.w[k] for k in keys], dim=0)
                        qcat = fake_quant(cat, fmt).to(dt)
                        for k, q in zip(keys, torch.split(qcat, [self.model.w[k].shape[0] for k in keys])):
                            self.model.w[k] = q
        acts: dict[str, str] = {}
        for cls, fmt in rec.get("act", {}).items():
            for tmpl in qa.CLASSES[cls]:
                for i in range(64):
                    for n in _parts(tmpl.format(i=i) + ".weight"):
                        if n in self.model.w:
                            acts[n[: -len(".weight")]] = fmt
        if acts:
            st = {"acts": acts, "last": None}
            self.model._qat_st = st

            def qat_lin(m_self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
                fmt = st["acts"].get(name)
                if fmt is not None:
                    last = st["last"]
                    if last is not None and last[0] is x and last[1] == fmt:
                        x = last[2]
                    else:
                        q = act_fake_quant(x.detach(), fmt)
                        xq = x + (q - x).detach() if x.requires_grad else q
                        st["last"] = (x, fmt, xq)
                        x = xq
                return Pi05Torch.lin(m_self, x, name, bias)

            self.model.lin = types.MethodType(qat_lin, self.model)

    def parameters(self) -> list[torch.Tensor]:
        if self.lora is not None:
            return self.lora.parameters()
        ps = list(self.masters.values())
        if self.rotator is not None:
            ps += list(self.rotator.parameters())
        return ps

    def optimizer_groups(self, lr: float, weight_decay: float, treewy_lr: float) -> list[dict]:
        if self.lora is not None or self.rotator is None:
            return [{"params": self.parameters(), "lr": lr, "weight_decay": weight_decay}]
        return [
            {"params": list(self.masters.values()), "lr": lr, "weight_decay": weight_decay},
            {"params": list(self.rotator.parameters()), "lr": treewy_lr, "weight_decay": 0.0},
        ]

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def refresh(self) -> None:
        """Student: compute copies of the fp32 masters (differentiable TreeWY64 + casts + optional STE QAT fake-quant)."""
        if self.masters:
            dt = self.model.dtype
            if self.rotator is not None:
                skip_frozen = ("vision_tower.", "multi_modal_projector.") if self.args.freeze_vision else ()
                raw_w = {
                    **{
                        k: v.detach().float()
                        for k, v in self._frozen_clean.items()
                        if k != "prefix_lm.embed_tokens.weight" and not k.startswith(skip_frozen)
                    },
                    **self.masters,
                }
                eff = self.rotator.apply_to_weights(raw_w, include_embed_tokens=False)
                active_keys = list(eff.keys())
            else:
                eff = self.masters
                active_keys = list(self.masters.keys())

            if not getattr(self, "qat_w", None):
                for k in active_keys:
                    self.model.w[k] = eff[k].to(dt)
            else:
                from pi05_vllm.quant_formats import fake_quant

                for k in active_keys:
                    if k not in self._qat_keys:
                        self.model.w[k] = eff[k].to(dt)
                for keys, fmt in self.qat_w:
                    if len(keys) == 1:
                        k = keys[0]
                        m = eff[k]
                        mb = m.to(dt)
                        with torch.no_grad():
                            q = fake_quant(m, fmt).to(dt)
                        self.model.w[k] = mb + (q - mb).detach()
                    else:
                        ms = [eff[k] for k in keys]
                        cat = torch.cat(ms, dim=0)
                        with torch.no_grad():
                            qcat = fake_quant(cat, fmt).to(dt)
                        for k, m, q in zip(keys, ms, torch.split(qcat, [t.shape[0] for t in ms])):
                            mb = m.to(dt)
                            self.model.w[k] = mb + (q - mb).detach()
                if hasattr(self.model, "_qat_st"):
                    self.model._qat_st["last"] = None
            self.model._cond_cache = {}

    @contextlib.contextmanager
    def teacher_view(self):
        """The teacher as it is: adapters off (lora mode shares the teacher's weights)."""
        saved = self.teacher.lora
        self.teacher.lora = {}
        try:
            if getattr(self.teacher, "_fq", None) is not None:  # --weights: the original weights and plain linears
                from pi05_train import fakequant

                with fakequant.reference(self.teacher):
                    yield self.teacher
            else:
                yield self.teacher
        finally:
            self.teacher.lora = saved

    def image_tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        b = imgs.shape[0]
        ctx = contextlib.nullcontext() if (self.grad_vision and torch.is_grad_enabled()) else torch.no_grad()
        with ctx:
            patches = letterbox_patches(imgs.device) if self.args.patches == "letterbox" else None
            pool_mode = self.args.tokens if self.args.tokens in ("asym192", "hier128") else "pool2"
            tok = self.model.vision(
                imgs.flatten(0, 1), patches=patches, checkpoint=self.grad_vision,
                pool_at=self.args.merge_vit, pool_mode=pool_mode, drop=self.vit_drop, par=self.vit_par,
            )
        if self.args.merge_vit is not None and pool_mode in ("asym192", "hier128"):
            return tok
        return tok.view(b, self.cams * tok.shape[1], -1)

    def prefix(self, imgs: torch.Tensor, ids, checkpoint: bool):
        """(kv, valid, pos0, image tokens before pooling) of the trained model with its levers."""
        tok = self.image_tokens(imgs)
        if self.args.merge_vit is not None:  # pool2 / asym192 tokens straight out of SigLIP
            rows = tok
            ipos = torch.tensor(merged_image_positions(self.args.tokens, self.cams), device=tok.device,
                                dtype=torch.float32)
        elif self.args.tokens == "pool2":
            rows, ipos = pool2_rows(tok, self.cams)
        elif self.args.tokens == "asym192":
            rows = asym192_pool(tok.view(tok.shape[0], self.cams, 256, -1))
            ipos = torch.tensor(merged_image_positions("asym192", self.cams), device=tok.device, dtype=torch.float32)
        elif self.args.patches == "letterbox":
            rows, ipos = tok, letterbox_positions(self.cams, tok.device)
        else:
            rows = tok
            ipos = torch.arange(self.cams * 256, device=tok.device, dtype=torch.float32)
        img_bias = None
        if self.args.prop != "none":  # lever prop: 1-tier (+log 4) for pool2, 2-tier (+log 4 / +log 2) for asym192
            img_bias = merged_image_bias(self.args.tokens, self.cams, rows.device)
        h, pos, valid, bias, pos0 = assemble(self.model, rows, ipos, img_bias, ids, self.cams)
        kv = self.model.prefix(h, pos, valid, bias=bias if self.args.prop in ("prefix", "both") else None,
                               skip=self.args.skip, checkpoint=checkpoint, kv_only=self.kv_only)
        self.exp_bias = bias if self.args.prop in ("expert", "both") else None  # for velocity() and sample()
        return kv, valid, pos0, tok

    def teacher_features(self, t, imgs: torch.Tensor, ids):
        """The teacher's prefix under the levers it was trained with (the original: all 512 image tokens; a distilled
        checkpoint: its note's tokens, merge and prop). Returns (kv_t, valid_t, teacher image rows, whether those rows
        have the student's layout, the token reference in the layout of image_tokens(), pos0, the expert's attention
        bias under the teacher's levers)."""
        lev, b, full = self.t_lev, imgs.shape[0], None
        if lev["merge_vit"] is not None:
            t_mode = lev["tokens"] if lev["tokens"] in ("asym192", "hier128") else "pool2"
            tok_t = t.vision(imgs.flatten(0, 1), pool_at=lev["merge_vit"], pool_mode=t_mode)
            rows = tok_t if t_mode in ("asym192", "hier128") else tok_t.view(b, self.cams * tok_t.shape[1], -1)
            ipos = torch.tensor(merged_image_positions(t_mode, self.cams), device=t.device, dtype=torch.float32)
        else:
            full = t.vision(imgs.flatten(0, 1)).view(b, self.cams * 256, -1)
            if lev["tokens"] == "pool2":
                rows, ipos = pool2_rows(full, self.cams)
            elif lev["tokens"] == "asym192":
                rows = asym192_pool(full.view(b, self.cams, 256, -1))
                ipos = torch.tensor(merged_image_positions("asym192", self.cams), device=t.device, dtype=torch.float32)
            else:
                rows, ipos = full, torch.arange(self.cams * 256, device=t.device, dtype=torch.float32)
        ib = merged_image_bias(lev["tokens"], self.cams, t.device) if lev["prop"] != "none" else None
        h, pos, valid, bias, pos0 = assemble(t, rows, ipos, ib, ids, self.cams)
        kv = t.prefix(h, pos, valid, bias=bias if lev["prop"] in ("prefix", "both") else None)
        t_layout = lev["tokens"] if (lev["merge_vit"] is not None or lev["tokens"] in ("pool2", "asym192", "hier128")) else "all"
        s_layout = self.args.tokens if (self.args.merge_vit is not None or self.args.tokens in ("pool2", "asym192", "hier128")) else "all"
        if self.args.merge_vit is not None:
            if t_layout == s_layout:
                tok_ref = rows
            elif full is None:
                raise SystemExit("--tok-weight: teacher and student merge inside SigLIP with different token layouts")
            elif self.args.tokens == "asym192":
                tok_ref = asym192_pool(full.view(b, self.cams, 256, -1))
            else:
                tok_ref = pool2_rows(full, self.cams)[0]
        elif self.args.patches == "letterbox":  # the teacher's tokens at the student's 320 content patches
            lb = letterbox_patches(t.device)
            tok_ref = torch.cat([full[:, c * 256 + lb] for c in range(self.cams)], dim=1)
        else:  # SigLIP's 512 tokens before pooling
            tok_ref = full
        same_rows = (t_layout == s_layout) and self.args.patches == "all"
        return (kv, valid, rows.shape[1], same_rows, tok_ref, pos0,
                bias if lev["prop"] in ("expert", "both") else None)

    def state(self) -> dict:
        if self.lora is not None:
            return {"mode": "lora", "lora": self.lora.state_dict()}
        st = {"mode": "student", "keep_text": self.keep_text, "keep_vit": self.keep_vit, "config": self.cfg,
              "weights": {k: m.detach().to("cpu", torch.bfloat16) for k, m in self.masters.items()}}
        if self.rotator is not None:
            st["rotator"] = {k: v.detach().cpu() for k, v in self.rotator.state_dict().items()}
        return st

    @torch.no_grad()
    def export(self, out_dir: str, note: dict) -> None:
        if self.lora is not None:
            fq = getattr(self.teacher, "_fq", None)  # --weights: merge into the reference weights, not the deployed
            w = fq["ref"] if fq is not None else self.teacher.w
            export_checkpoint(self.args.model, self.lora.merged(w), self.teacher.cfg, out_dir, note)
        elif self.rotator is not None:
            clean = self.rotator.export_weights(self.masters, self._frozen_clean, dtype=self.model.dtype)
            export_checkpoint(self.args.model, clean, self.cfg, out_dir, note)
        else:
            if getattr(self, "qat_w", None):
                # Export clean bf16 masters (and clean frozen vision weights) so calibrate_quant quantizes them cleanly.
                dt = self.model.dtype
                clean = {**self._frozen_clean, **{k: m.detach().to(dt) for k, m in self.masters.items()}}
                export_checkpoint(self.args.model, clean, self.cfg, out_dir, note)
            else:
                self.refresh()
                export_checkpoint(self.args.model, self.model.w, self.cfg, out_dir, note)


class WeightAverage:
    """Exponential moving average of the trained parameters (--ema D, 2026-12-16): after every step
    avg <- d avg + (1 - d) p with d = min(D, (1 + t) / (10 + t)), t counting updates. Adapters trained at a constant rate
    jitter between evaluations (a5_r32's dev shift moved between 0.04 and 0.14), which an average removes. applied()
    puts the averages into the parameters (evaluation, export) and the raw values back afterwards."""

    def __init__(self, params: list[torch.Tensor], decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"the averaging decay must lie in (0, 1), got {decay}")
        self.params, self.decay, self.t = params, decay, 0
        self.avg = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self) -> None:
        d = min(self.decay, (1 + self.t) / (10 + self.t))
        self.t += 1
        torch._foreach_lerp_(self.avg, [p.detach() for p in self.params], 1.0 - d)

    @contextlib.contextmanager
    def applied(self):
        with torch.no_grad():
            raw = [p.detach().clone() for p in self.params]
            for p, a in zip(self.params, self.avg):
                p.copy_(a)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, r in zip(self.params, raw):
                    p.copy_(r)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "t": self.t, "avg": [a.cpu() for a in self.avg]}

    @torch.no_grad()
    def load_state_dict(self, st: dict) -> None:
        if [a.shape for a in st["avg"]] != [a.shape for a in self.avg]:
            raise SystemExit("--resume: the saved weight average has other shapes than this run's parameters")
        for a, s in zip(self.avg, st["avg"]):
            a.copy_(s.to(a.device, a.dtype))
        self.t = int(st["t"])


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


def online_endpoints(d: "Distilled", feats, b: int, samples: int):
    """(noise, x0), each [B, S, H, A]: fresh noise and the teacher's euler10 sample from each noise on this step's
    frames (feats: teacher_features() of them). The endpoint objective's targets under --targets online, where the
    frames may be augmented (--augment), which the cache cannot hold."""
    kv_t, valid_t, pos0_t, bias_t = feats[0], feats[1], feats[5], feats[6]
    m = d.teacher
    noise = torch.randn(b, samples, m.horizon, m.action_dim, device=pos0_t.device)
    x = noise
    sch = get_schedule("euler10")
    with torch.no_grad(), d.teacher_view() as t:
        for tk, hk in zip(sch.times, sch.steps):
            tt = torch.full((b, samples), float(tk), device=x.device)
            x = x + hk * t.velocity(kv_t, valid_t, pos0_t, x, tt, bias=bias_t).float()
    return noise, x


def energy_distance(x: torch.Tensor, y: torch.Tensor, pair: torch.Tensor | None = None) -> torch.Tensor:
    """Per frame: 2 E|X - Y| - E|X - X'| - E|Y - Y'| between sample sets x [B, S, ...] and y [B, T, ...] (flattened
    per sample; distances with a 1e-8 floor inside the root, so the gradient is finite on the diagonal).
    pair (long [S]): the y sample that each x sample shares its noise with (the endpoint objective's picked cached
    noises; evaluate()'s identical noises). Matched pairs are not independent draws, so the cross term skips them, as
    scripts/dist_gate.py --paired does. Before 2026-12-16 they were included: the cross term came out low by about the
    matched share (4 of 32 pairs in training), and at the teacher's own samples the loss pushed samples apart, so
    one-pass adapters trained with it came out 7-11% too wide (a1_k1, a6_e3; REPORT.md, round 3)."""
    xf, yf = x.flatten(2), y.flatten(2)

    def dist(a, b):
        return ((a[:, :, None] - b[:, None]).pow(2).sum(-1) + 1e-8).sqrt()

    def mean_without(dd: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:  # [B, S, T] skipping (i, idx[i])
        keep = torch.ones(dd.shape[1:], dtype=torch.bool, device=dd.device)
        keep[torch.arange(dd.shape[1], device=dd.device), idx.to(dd.device)] = False
        return (dd * keep).sum(dim=(1, 2)) / keep.sum()

    cross = dist(xf, yf)
    cross_mean = cross.mean(dim=(1, 2)) if pair is None else mean_without(cross, pair)
    within_x = mean_without(dist(xf, xf), torch.arange(xf.shape[1]))
    within_y = mean_without(dist(yf, yf), torch.arange(yf.shape[1]))
    return 2 * cross_mean - within_x - within_y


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
        acc["energy"].append(energy_distance(o8.float(), t8.float(), pair=torch.arange(samples)).cpu())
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
                        "the teacher's euler10 trajectories from fresh noise on each step's frames (after --augment); "
                        "endpoint objective: the cache's noises and samples, or --teacher-samples fresh noises per "
                        "frame and the teacher's euler10 samples from them")
    p.add_argument("--augment", type=float, default=0.0,
                   help="share of frames augmented as openpi trains pi0.5 (exterior camera: 95%% crop, resize, "
                        "rotation within 5 degrees; every camera: brightness, contrast, saturation); needs "
                        "--targets online")
    p.add_argument("--augment-mode", default="openpi", choices=("openpi", "multi_cam", "r1_perturb"),
                   help="openpi: exterior 95%% crop + ColorJitter; multi_cam: independent per-camera content-box "
                        "crop + blur + jitter; r1_perturb: perturb.py-aligned 6-kind R1 perturbations")
    p.add_argument("--on-policy", type=float, default=0.0,
                   help="--targets online: share of each frame's samples whose points follow the trained model's "
                        "own euler10 trajectory (no gradient through it); the targets stay the teacher's velocity")
    p.add_argument("--teacher-samples", type=int, default=8,
                   help="--objective endpoint --targets online: fresh noises per frame (the cache holds 8); the model "
                        "starts from --samples of them, and the energy term compares with the teacher's samples "
                        "from all of them")
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--tokens", default="all", choices=("all", "pool2", "asym192", "hier128"))
    p.add_argument("--arch-preset", default="none",
                   choices=("none", "fast2x", "fast3x", "fast3x_asym", "fast5x", "fast5x_8l",
                            "fast5x_asym", "fast5x_8l_asym", "droid_r1_2x", "droid_r1_2x_14l"),
                   help="named student layer-pruning preset (fast2x: 10L/14L; fast3x: 8L/10L FFN=8192; "
                        "fast3x_asym: 9L/12L FFN=8192; fast5x: 7L/10L FFN=6144; fast5x_8l: 8L/10L FFN=6144; "
                        "fast5x_asym: 7L/11L FFN=6144 asym192; fast5x_8l_asym: 8L/11L FFN=6144 asym192; "
                        "droid_r1_2x: 18L/16L full-FFN=16384 kv:4.6.8.10.12.14.15.16; droid_r1_2x_14l: 14L/15L FFN=8192)")
    p.add_argument("--vit-drop", default="none",
                   help="vitdrop=A:B under training: SigLIP layers A..B-1 do not run (pi05_vllm/lossy.py; with "
                        "--patches all and no --merge-vit)")
    p.add_argument("--vit-par", default="none",
                   help="vitpar=A:K under training: SigLIP layers from A on run side by side in groups of K "
                        "(pi05_vllm/lossy.py; not with --vit-drop, --patches letterbox or --merge-vit)")
    p.add_argument("--patches", default="all", choices=("all", "letterbox"),
                   help="patches=letterbox under training: SigLIP sees the 160 content patches per camera (not with "
                        "--tokens pool2 or --merge-vit)")
    p.add_argument("--skip", type=int, default=0, help="depth=skip:N under training")
    p.add_argument("--weights", default=None,
                   help="deployed numerics under training: a quantisation artifact calibrated on --model (e.g. "
                        "q1v_a14_s2; pi05_train/fakequant.py: its dequantised weights, its activation quantisation with "
                        "straight-through gradients); --mode lora, --targets cache. The teacher views, the eval's "
                        "reference and --export use the reference weights (2026-12-17, strict 5 ms stage 4)")
    p.add_argument("--kv-only", default="none", metavar="A.B.C",
                   help="depth=kv:A.B.C under training: these Gemma layers only project K/V (pi05_vllm/lossy.py; "
                        "instead of --skip, --mode lora)")
    p.add_argument("--merge-vit", type=int, default=None,
                   help="merge=vit:K under training (needs --tokens pool2|asym192): SigLIP pools patches before its "
                        "layer K (the trained model's own index)")
    p.add_argument("--towers", default="prefix,expert", help="lora: adapters on prefix, expert, siglip")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=None, help="lora scale alpha / rank (default alpha = rank)")
    p.add_argument("--keep-text", default=None, help="student: Gemma + expert layers kept (list, every:K)")
    p.add_argument("--keep-vit", default=None, help="student: SigLIP layers kept")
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
                   help="endpoint or meanflow: weight of the energy distance between each frame's samples and its 8 cached "
                        "teacher samples (first 8 actions, robot dims), against collapse toward the mean")
    p.add_argument("--meanflow-weight", type=float, default=0.0,
                   help="velocity + cache: auxiliary 1-pass t=1 MeanFlow consistency loss (eps - v(eps, t=1)) vs x0_t, "
                        "training a single checkpoint simultaneously for 1-pass and 2-pass decoding")
    p.add_argument("--cache-model", default=None,
                   help="checkpoint the teacher caches were built with (default --model): lets --model be a trained "
                        "student that keeps learning the original's targets; the feature terms and the eval's "
                        "reference stay --model")
    p.add_argument("--prop", default="none", choices=("none", "prefix", "expert", "both"),
                   help="lever prop (with --tokens pool2): +log 4 on the pooled image tokens' attention logits in "
                        "Gemma (prefix), in the expert (expert) or both; deploy with prop=<the same>")
    p.add_argument("--init-adapter", default="",
                   help="--mode lora: start from another run's adapter.pt (same towers and rank) with a fresh step count, "
                        "schedule and optimizer; --resume continues that run's schedule instead")
    p.add_argument("--resume", default=None,
                   help="continue from a student.pt (--mode student, same layers and pruning) or adapter.pt (--mode "
                        "lora, same targets and rank) this trainer saved: its weights replace the initial ones, and "
                        "the step count, the --max-minutes budget and the learning-rate schedule continue from the "
                        "save, with a fresh optimizer (200 steps of warmup again); scripts/modal_app.py adds it when "
                        "Modal reruns a preempted training step")
    p.add_argument("--export-only", action="store_true",
                   help="with --resume: no training; evaluate the saved weights on the dev frames and --export them")
    p.add_argument("--init-weights", default=None,
                   help="--mode student: initialize student weights from this checkpoint while keeping --model as the lossless teacher")
    p.add_argument("--qat-recipe", default=None,
                   help="--mode student: exact STE weight + activation fake-quantization for a quant_apply.RECIPES recipe (e.g. q4a8_f, q4nv)")
    p.add_argument("--freeze-vision", action="store_true",
                   help="--mode student: freeze SigLIP + projector (statically quantized if --qat-recipe) and train Gemma + Expert only")
    p.add_argument("--treewy", action="store_true",
                   help="--mode student: fold norms + Hadamard + learnable TreeWY64 orthogonal rotations during QAT (folded offline at export)")
    p.add_argument("--treewy-lr", type=float, default=1e-3,
                   help="learning rate for TreeWY64 rotation & GeGLU scaling parameters (default 1e-3)")
    p.add_argument("--whiten-cache", action="store_true",
                   help="weight robot action dims by normalized 1/sigma_d^2 seed-std units (aligned with R1 dist_gate.py)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--points", type=int, default=3)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (lora), 3e-5 (student)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--ema", type=float, default=0.0,
                   help="decay of an exponential moving average of the trained weights (0: off; 0.999). The average is "
                        "what dev evaluation (event eval) and --export use; the raw weights are scored beside it "
                        "(event eval_raw) and training continues from them")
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
    if args.arch_preset == "fast2x":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast2x requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST2X_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST2X_KEEP_VIT
    elif args.arch_preset == "fast3x":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast3x requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST3X_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST3X_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 8192
    elif args.arch_preset == "fast3x_asym":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast3x_asym requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST3X_ASYM_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST3X_ASYM_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 8192
    elif args.arch_preset == "fast5x":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast5x requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST5X_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST5X_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 6144
    elif args.arch_preset == "fast5x_8l":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast5x_8l requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST5X_8L_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST5X_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 6144
    elif args.arch_preset == "fast5x_asym":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast5x_asym requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST5X_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST5X_ASYM_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 6144
    elif args.arch_preset == "fast5x_8l_asym":
        if args.mode != "student":
            raise SystemExit("--arch-preset fast5x_8l_asym requires --mode student")
        if args.keep_text is None:
            args.keep_text = FAST5X_8L_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = FAST5X_ASYM_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 6144
    elif args.arch_preset == "droid_r1_2x":
        if args.mode != "student":
            raise SystemExit("--arch-preset droid_r1_2x requires --mode student")
        if args.keep_text is None:
            args.keep_text = DROID_R1_2X_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = DROID_R1_2X_KEEP_VIT
        if args.kv_only == "none" and args.skip == 0:
            args.kv_only = DROID_R1_2X_KV_ONLY
    elif args.arch_preset == "droid_r1_2x_14l":
        if args.mode != "student":
            raise SystemExit("--arch-preset droid_r1_2x_14l requires --mode student")
        if args.keep_text is None:
            args.keep_text = DROID_R1_2X_14L_KEEP_TEXT
        if args.keep_vit is None:
            args.keep_vit = DROID_R1_2X_14L_KEEP_VIT
        if args.ffn_keep == 0:
            args.ffn_keep = 8192
    if args.treewy and args.mode != "student":
        raise SystemExit("--treewy requires --mode student")
    if args.keep_text is None:
        args.keep_text = "every:2"
    if args.keep_vit is None:
        args.keep_vit = "every:2"
    if args.lr is None:
        args.lr = 2e-4 if args.mode == "lora" else 3e-5
    if not 1 <= args.passes <= 4:
        raise SystemExit("--passes must be 1..4")
    if args.kv_only != "none":
        from pi05_vllm.lossy import LossyConfig

        if args.skip:
            raise SystemExit("--kv-only replaces --skip (skip:1 is --kv-only 16)")
        try:
            LossyConfig.parse(f"depth=kv:{args.kv_only}")
        except ValueError as e:
            raise SystemExit(f"--kv-only: {e}") from None
    if args.weights and (args.mode != "lora" or args.targets != "cache"):
        raise SystemExit("--weights needs --mode lora and --targets cache (the targets come from the cached teacher)")
    if args.meanflow_weight > 0 and (args.objective != "velocity" or args.targets != "cache"):
        raise SystemExit("--meanflow-weight needs --objective velocity and --targets cache")
    if args.energy_weight > 0 and args.objective != "endpoint" and args.meanflow_weight <= 0:
        raise SystemExit("--energy-weight needs --objective endpoint or --meanflow-weight > 0")
    if args.prop != "none" and args.tokens not in ("pool2", "asym192", "hier128"):
        raise SystemExit("--prop needs --tokens pool2, asym192, or hier128 (it biases the pooled image tokens)")
    if args.merge_vit is not None and args.tokens not in ("pool2", "asym192", "hier128"):
        raise SystemExit("--merge-vit needs --tokens pool2, asym192, or hier128")
    if args.tokens == "hier128" and args.merge_vit is None:
        raise SystemExit("--tokens hier128 requires --merge-vit K (two-stage ViT merging)")
    if args.vit_drop != "none" or args.vit_par != "none":
        try:  # the levers' own checks (range, patches=all, no merge, not both)
            LossyConfig.parse(f"vitdrop={args.vit_drop},vitpar={args.vit_par}"
                              + (",patches=letterbox" if args.patches != "all" else "")
                              + (f",tokens={args.tokens},merge=vit:{args.merge_vit}" if args.merge_vit is not None else ""))
        except ValueError as e:
            raise SystemExit(f"--vit-drop / --vit-par: {e}") from None
    if args.patches != "all" and (args.tokens != "all" or args.merge_vit is not None):
        raise SystemExit("--patches letterbox trains on all content tokens: not with --tokens pool2|asym192 or --merge-vit")
    if args.resume and args.mode not in ("student", "lora"):
        raise SystemExit("--resume supports --mode student and --mode lora")
    if args.export_only and not args.resume:
        raise SystemExit("--export-only needs --resume")
    if args.targets == "online":
        if args.on_policy > 0 and args.objective != "velocity":
            raise SystemExit("--on-policy needs --objective velocity")
        if args.objective == "endpoint" and not 0 < args.samples <= args.teacher_samples:
            raise SystemExit("--targets online --objective endpoint: --samples must be 1 to --teacher-samples")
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
    numerics = None
    if args.weights:  # the trained model runs the artifact's numerics; teacher_view() and export() undo them
        from pi05_train import fakequant

        numerics = fakequant.install(teacher, args.weights)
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
    start_step, train_s0, saved_avg = 0, 0.0, None
    if args.init_adapter and (args.mode != "lora" or args.resume):
        raise SystemExit("--init-adapter needs --mode lora and no --resume")
    if (args.resume or args.init_adapter) and args.mode == "lora":  # saved adapters with the same targets and rank
        src = args.resume or args.init_adapter
        st = torch.load(src, map_location="cpu", weights_only=False)
        ab = st.get("lora", {}).get("ab", {})
        missing, extra = set(d.lora.ab) - set(ab), set(ab) - set(d.lora.ab)
        if st.get("mode") != "lora" or st["lora"]["rank"] != d.lora.rank or missing or (args.resume and extra):
            raise SystemExit(f"{src}: not adapters of this run's targets and rank {d.lora.rank}")
        if extra:  # --init-adapter from a run with more full layers: the layers this run reduced have fewer linears
            print(f"{src}: {len(extra)} adapters unused here, e.g. {sorted(extra)[0]}", flush=True)
        with torch.no_grad():
            for n, (a, b) in d.lora.ab.items():
                a.copy_(ab[n][0].to(a.device, a.dtype))
                b.copy_(ab[n][1].to(b.device, b.dtype))
        if args.resume:
            start_step, train_s0, saved_avg = int(st.get("step", 0)), float(st.get("train_s", 0.0)), st.get("ema")
        else:
            emit({"event": "init_adapter", "path": src, "its_step": int(st.get("step", 0))})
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
            if d.rotator is not None and "rotator" in st:
                d.rotator.load_state_dict({k: v.to(teacher.device) for k, v in st["rotator"].items()})
        start_step, train_s0, saved_avg = int(st.get("step", 0)), float(st.get("train_s", 0.0)), st.get("ema")
        del st
    feat = args.mode == "student" and (args.kv_weight > 0 or args.tok_weight > 0)
    emit({"event": "start", "mode": args.mode, "train_frames": len(data), "dev_frames": len(dev),
          "trainable_params": d.num_params(), "load_s": round(time.time() - t0, 1), "numerics": numerics,
          "args": vars(args)})
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers > 0 else None)
    params = d.parameters()
    ema = WeightAverage(params, args.ema) if args.ema > 0 else None
    if ema is not None and saved_avg is not None:
        ema.load_state_dict(saved_avg)
    opt = torch.optim.AdamW(d.optimizer_groups(args.lr, args.weight_decay, args.treewy_lr), betas=(0.9, 0.95))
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
        score = lambda: evaluate(d, dev, robot, args.eval_samples, memo=memo, schedule=flow.name,  # noqa: E731
                                 ref=ref["model"])
        if ema is not None and step > start_step:
            emit({"event": "eval_raw", "step": step, **score()})
        with ema.applied() if ema is not None else contextlib.nullcontext():
            emit({"event": "eval", "step": step, **score()})

    def save(step):  # atomic: a probe may read the checkpoint while training goes on
        path = out / ("adapter.pt" if args.mode == "lora" else "student.pt")
        torch.save({**d.state(), "args": vars(args), "step": step, "teacher": args.model,
                    "train_s": time.time() - t_start, **({"ema": ema.state_dict()} if ema is not None else {})},
                   path.with_name(path.name + ".tmp"))
        os.replace(path.with_name(path.name + ".tmp"), path)

    run_eval(start_step)
    if ref["model"] is not None:  # the memo now holds every batch's reference chunks
        ref["model"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sigma_w: torch.Tensor | None = None
    dim_w: torch.Tensor | None = None
    if args.whiten_cache:
        with torch.no_grad():
            if cache is not None:
                u_ns = cache.usable_indices()
                n_est = min(512, len(u_ns))
                sample_ns = [u_ns[int(i)] for i in torch.linspace(0, len(u_ns) - 1, n_est).round().long()]
                fin_est = cache.final(sample_ns)[:, :, :8, :robot].float()
            else:
                fin_est = torch.cat([v[:, :, :8, :robot].float().cpu() for v in memo.values()], dim=0)
            sigma_w = fin_est.var(dim=1).mean(dim=(0, 1)).sqrt().clamp(min=1e-3).to(teacher.device)
            dim_w = 1.0 / sigma_w.pow(2)
            dim_w = dim_w / dim_w.mean()
            emit({"event": "whiten", "sigma": [round(float(x), 5) for x in sigma_w.cpu()],
                  "dim_w": [round(float(x), 3) for x in dim_w.cpu()]})
    step, t_start, seen, stop = start_step, time.time() - train_s0, 0, args.export_only
    clock["start"], t_run = t_start, time.time()
    zero = torch.zeros((), device=teacher.device)
    while not stop:
        for imgs, ids, metas in loader:
            imgs = imgs.to(teacher.device, non_blocking=True)
            if args.augment > 0:  # the student and the teacher see the same augmented frames
                if args.augment_mode == "multi_cam":
                    imgs = augment_images_multicam(imgs, args.augment)
                elif args.augment_mode == "r1_perturb":
                    imgs = augment_images_r1_perturb(imgs, args.augment)
                else:
                    imgs = augment_images(imgs, args.augment)
            b = len(ids)
            d.refresh()
            kv, valid, pos0, tok = d.prefix(imgs, ids, checkpoint=True)
            loss_e = zero
            loss_mf = zero
            tf = None
            if feat or args.targets == "online":  # the teacher's prefix under its own levers (no gradient)
                with torch.no_grad(), d.teacher_view() as t:
                    tf = d.teacher_features(t, imgs, ids)
            if args.objective == "velocity":
                if args.targets == "online":
                    x_sel, t_sel, v_t = online_targets(
                        d, tf, b, args.samples, args.points, args.on_policy,
                        lambda x, tt, kv=kv, valid=valid, pos0=pos0: d.model.velocity(
                            kv, valid, pos0, x, tt, bias=d.exp_bias
                        ),
                    )
                    v_s = d.model.velocity(kv, valid, pos0, x_sel, t_sel, bias=d.exp_bias)
                    loss_v = _weighted_mse_dim(v_s, v_t, robot, dim_w)
                elif args.meanflow_weight > 0:
                    pts, vel, fin = cache.trajectory([m["n"] for m in metas])
                    pick = torch.randperm(cache.samples)[: args.samples]
                    sel = torch.randperm(len(cache.times))[: args.points]
                    x_sel = pts[:, pick][:, :, sel].flatten(1, 2).to(teacher.device, non_blocking=True)
                    v_t = vel[:, pick][:, :, sel].flatten(1, 2).to(teacher.device, non_blocking=True)
                    t_sel = torch.tensor([cache.times[k] for k in sel.tolist()], device=teacher.device).repeat(
                        args.samples
                    ).expand(b, -1)
                    eps = pts[:, pick, 0].to(teacher.device, non_blocking=True)
                    x0_t = fin[:, pick].to(teacher.device, non_blocking=True)
                    t_ones = torch.ones((b, args.samples), device=teacher.device)
                    n_traj = x_sel.shape[1]
                    v_all = d.model.velocity(
                        kv, valid, pos0, torch.cat([x_sel, eps], dim=1), torch.cat([t_sel, t_ones], dim=1),
                        bias=d.exp_bias,
                    )
                    v_s, v_mf = v_all[:, :n_traj], v_all[:, n_traj:]
                    loss_v = _weighted_mse_dim(v_s, v_t, robot, dim_w)
                    x0_hat = eps.float() - v_mf.float()
                    loss_mf = _weighted_mse_dim(x0_hat, x0_t, robot, dim_w)
                    if args.energy_weight > 0:
                        y = fin.to(teacher.device, non_blocking=True)
                        ex_s = x0_hat[:, :, :8, :robot]
                        ex_y = y[:, :, :8, :robot].float()
                        if sigma_w is not None:
                            ex_s, ex_y = ex_s / sigma_w, ex_y / sigma_w
                        loss_e = energy_distance(ex_s, ex_y, pair=pick).mean()
                else:
                    x_sel, t_sel, v_t = cached_targets(cache, [m["n"] for m in metas], args.samples, args.points,
                                                       teacher.device)
                    v_s = d.model.velocity(kv, valid, pos0, x_sel, t_sel, bias=d.exp_bias)
                    loss_v = _weighted_mse_dim(v_s, v_t, robot, dim_w)
            else:  # endpoint: K Euler passes from the teacher's noises onto its 10-step samples from them
                if args.targets == "online":  # fresh noises; the energy term sees all --teacher-samples of them
                    x, fin = online_endpoints(d, tf, b, args.teacher_samples)
                    pick = torch.arange(args.samples)
                    x, x0_t = x[:, pick], fin[:, pick]
                else:
                    pts, _, fin = cache.trajectory([m["n"] for m in metas])
                    pick = torch.randperm(cache.samples)[: args.samples]
                    x = pts[:, pick, 0].to(teacher.device, non_blocking=True)
                    x0_t = fin[:, pick].to(teacher.device, non_blocking=True)
                for tk, hk in zip(flow.times, flow.steps):
                    x = x + hk * d.model.velocity(kv, valid, pos0, x, torch.full(x.shape[:2], tk, device=x.device),
                                                  bias=d.exp_bias)
                loss_v = _weighted_mse_dim(x, x0_t, robot, dim_w)
                if args.energy_weight > 0:  # against all of the frame's cached teacher samples
                    y = fin.to(teacher.device, non_blocking=True)
                    ex_s = x[:, :, :8, :robot].float()
                    ex_y = y[:, :, :8, :robot].float()
                    if sigma_w is not None:
                        ex_s, ex_y = ex_s / sigma_w, ex_y / sigma_w
                    loss_e = energy_distance(ex_s, ex_y, pair=pick).mean()
            loss_kv, loss_tok = zero, zero
            if feat:
                kv_t, valid_t, ni_t, same_rows, tok_ref = tf[:5]
                if args.kv_weight > 0:
                    ni_s = valid.shape[1] - (valid_t.shape[1] - ni_t)  # the student's image rows
                    terms = []
                    for j, m in enumerate(d.keep_text):
                        kv_t_v = d.rotator.rotate_v_vec(j, kv_t[m][1]) if d.rotator is not None else kv_t[m][1]
                        if same_rows:  # both pooled or both not: every row
                            terms += [nmse(kv[j][0], kv_t[m][0], valid_t), nmse(kv[j][1], kv_t_v, valid_t)]
                        else:  # the prompt rows only (the image rows differ)
                            vt = valid_t[:, ni_t:]
                            terms += [nmse(kv[j][0][:, ni_s:], kv_t[m][0][:, ni_t:], vt),
                                      nmse(kv[j][1][:, ni_s:], kv_t_v[:, ni_t:], vt)]
                    loss_kv = torch.stack(terms).mean()
                if args.tok_weight > 0:  # merged: against the teacher's 2x2 means (in the student's rotated basis)
                    t_ref = d.rotator.rotate_prefix_vec(tok_ref) if d.rotator is not None else tok_ref
                    loss_tok = nmse(tok, t_ref, torch.ones(tok.shape[:2], dtype=torch.bool, device=tok.device))
            loss = (loss_v + args.meanflow_weight * loss_mf + args.kv_weight * loss_kv
                    + args.tok_weight * loss_tok + args.energy_weight * loss_e)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update()
            step += 1
            seen += b
            if step % 50 == 0 or step <= 2:
                emit({"event": "train", "step": step, "loss_v": float(loss_v.detach()), "loss_mf": float(loss_mf.detach()),
                      "loss_e": float(loss_e.detach()), "loss_kv": float(loss_kv.detach()),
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
        lev += [f"patches={args.patches}"] if args.patches != "all" else []
        lev += [f"vitdrop={args.vit_drop}"] if args.vit_drop != "none" else []
        lev += [f"vitpar={args.vit_par}"] if args.vit_par != "none" else []
        lev += [f"merge=vit:{args.merge_vit}"] if args.merge_vit is not None else []
        lev += [f"prop={args.prop}"] if args.prop != "none" else []
        lev += [f"depth=skip:{args.skip}"] if args.skip else []
        lev += [f"depth=kv:{args.kv_only}"] if args.kv_only != "none" else []
        lev += [f"schedule=euler{args.passes}"] if args.objective == "endpoint" else []
        with ema.applied() if ema is not None else contextlib.nullcontext():  # --ema: the averaged weights
            d.export(args.export, {"run": str(out), "step": step, "tokens": args.tokens, "patches": args.patches,
                                   "vitdrop": args.vit_drop, "vitpar": args.vit_par,
                                   "skip": args.skip, "kv_only": args.kv_only,
                                   "merge_vit": args.merge_vit, "prop": args.prop, "objective": args.objective,
                                   "passes": args.passes if args.objective == "endpoint" else None,
                                   "energy_weight": args.energy_weight, "meanflow_weight": args.meanflow_weight,
                                   "mode": args.mode, "ema": args.ema,
                                   "weights": args.weights, "arch_preset": args.arch_preset,
                                   "levers": ",".join(lev)})  # the LossyConfig it was trained for
        emit({"event": "export", "dir": args.export})



if __name__ == "__main__":
    main()
