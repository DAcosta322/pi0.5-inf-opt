#!/usr/bin/env python
"""T1: distil openpi's 10-step sampler into K expert passes plus a SamplerHead (pi0.5 weights frozen).

  scripts/gpu_submit.sh --time 02:00:00 --name t1 python -m pi05_train.train_sampler --passes 1 --out results/train/k1

Per step: B frames from data/droid_train (scripts/fetch_droid_train.py), S noises each. The prefix runs once per
frame (no grad, full depth) and its K/V serve both the teacher (euler10 from eps, the R1 reference sampler) and the
student (K passes on a grid, then the head). Without --learn-grid the expert passes need no gradient and only the head
trains; with it the grid (t_mid for K = 2) and a noise scale train too, through the student's expert passes.
Loss: MSE on the robot dims of the normalised actions, actions 0-7 weighted 1 and the rest 0.25 (R1 and the DROID
client use the first 8).
Eval (every --eval-every steps and at the end), on the first --eval-frames clean frames of data/droid101_dev.npz
with 16 fixed noises each, against the teacher on the same noises: error, spread ratio (pooled within-frame std,
student / teacher) and the largest mean shift over the robot dims in seed-std units, R1-style; for the head, the
plain K-step sampler and C4's sampler (warp4s070, noise x 1.03).
--teacher-cache DIR (pi05_train/teacher_cache.py): the teacher's final samples and their noises come from the cache
(--samples of its noises per frame, drawn each step), so a step runs only SigLIP, the prefix and the student; the
frames are the cache's. Several training directories: comma-separated --train and --teacher-cache, in the same
order. A head for a distilled checkpoint (pi05_train/train_distill.py --export): --model that checkpoint,
--cache-model the original the caches were built with; the targets stay the original's samples, while the eval's
reference is --model's own euler10 (R1 compares with the original).
--weights NAME and --skip N (2026-12-17, strict 5 ms plan stage 2): the student's prefix and expert run under a
quantisation artifact's deployed numerics (pi05_train/fakequant.py: its dequantised weights and activation
quantisation) and the lever depth=skip:N, as the fast lane runs them; the targets come from the cache (the original
model) and the eval's teacher runs on the original weights at full depth.
Writes <out>/head.pt (state dict, head config, grid, noise scale, args) and <out>/log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.data import collate, eval_frames  # noqa: E402
from pi05_train.distill import CacheSet, TrainSet  # noqa: E402
from pi05_train.heads import SamplerHead  # noqa: E402
from pi05_train.model import Pi05Torch, assemble, pack_prefix  # noqa: E402
from pi05_vllm.lossy import LETTERBOX_ROWS, LossyConfig  # noqa: E402
from pi05_vllm.token_select import asym192_pool, merged_image_positions, merged_key_bias_tiers  # noqa: E402


def _merged_bias_tensor(tokens_mode: str, cams: int, device) -> torch.Tensor:
    (n1, b1), (n2, b2) = merged_key_bias_tiers(tokens_mode, cams)
    if n2 > 0:
        out = torch.empty(n2, device=device, dtype=torch.float32)
        out[:n1] = b1
        out[n1:n2] = b2
        return out
    return torch.full((n1,), b1, device=device, dtype=torch.float32)


def encode_student_prefix(
    model: Pi05Torch,
    imgs: torch.Tensor,
    ids: list[list[int]],
    *,
    tokens: str = "all",
    patches: str = "all",
    merge_vit: int | None = None,
    prop: str = "none",
    skip: int = 0,
    kv_only: frozenset[int] = frozenset(),
):
    """Run vision + prefix with optional `patches=letterbox`, early ViT merging (`pool2`/`asym192`/`hier128`), prop, skip, and kv_only."""
    if patches == "letterbox":
        r0, r1 = LETTERBOX_ROWS
        lb = torch.arange(r0 * 16, r1 * 16, device=imgs.device)
        b, cams = imgs.shape[:2]
        tok = model.vision(imgs.flatten(0, 1), patches=lb).view(b, cams * len(lb), -1)
        ipos = torch.cat([256.0 * c + lb.float() for c in range(cams)])
        h, pos, valid, _, pos0 = assemble(model, tok, ipos, None, ids, cams)
        kv = model.prefix(h, pos, valid, skip=skip, kv_only=kv_only)
        return kv, valid, pos0, None
    if tokens == "all" and merge_vit is None and prop == "none":
        h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
        kv = model.prefix(h, pos, valid, skip=skip, kv_only=kv_only)
        return kv, valid, pos0, None
    b, cams = imgs.shape[:2]
    if merge_vit is not None:
        pool_mode = tokens if tokens in ("asym192", "hier128") else "pool2"
        tok = model.vision(imgs.flatten(0, 1), pool_at=merge_vit, pool_mode=pool_mode)
        rows = tok if pool_mode in ("asym192", "hier128") else tok.view(b, cams * tok.shape[1], -1)
    else:
        full = model.vision(imgs.flatten(0, 1)).view(b, cams * 256, -1)
        if tokens == "asym192":
            rows = asym192_pool(full.view(b, cams, 256, -1))
        elif tokens == "pool2":
            d = full.shape[-1]
            rows = full.view(b, cams, 8, 2, 8, 2, d).float().mean(dim=(3, 5)).reshape(b, cams * 64, d).to(full.dtype)
        else:
            rows = full
    ipos = (
        torch.tensor(merged_image_positions(tokens, cams), device=rows.device, dtype=torch.float32)
        if tokens in ("pool2", "asym192", "hier128")
        else torch.arange(cams * 256, device=rows.device, dtype=torch.float32)
    )
    img_bias = _merged_bias_tensor(tokens, cams, rows.device) if prop != "none" else None
    h, pos, valid, bias, pos0 = assemble(model, rows, ipos, img_bias, ids, cams)
    kv = model.prefix(h, pos, valid, bias=bias if prop in ("prefix", "both") else None, skip=skip, kv_only=kv_only)
    exp_bias = bias if prop in ("expert", "both") else None
    return kv, valid, pos0, exp_bias


class Grid(torch.nn.Module):
    """K-pass grid from t = 1: t_mid (K = 2) as a sigmoid parameter, and scalar or per-dimension noise scale."""

    def __init__(self, passes: int, t_mid: float, noise_scale: float, learn: bool,
                 per_dim_noise: bool = False, action_dim: int = 32):
        super().__init__()
        self.passes = passes
        self.per_dim_noise = per_dim_noise
        self.logit = torch.nn.Parameter(torch.tensor(math.log(t_mid / (1 - t_mid))), requires_grad=learn)
        self.log_g = torch.nn.Parameter(torch.tensor(math.log(noise_scale)), requires_grad=learn and not per_dim_noise)
        if per_dim_noise:
            self.log_g_vec = torch.nn.Parameter(
                torch.full((action_dim,), math.log(noise_scale)), requires_grad=learn
            )
        else:
            self.log_g_vec = None

    def noise_scale_tensor(self) -> torch.Tensor:
        return self.log_g_vec.exp() if self.log_g_vec is not None else self.log_g.exp()

    def times_steps(self):
        if self.passes == 1:
            return [torch.ones(())], [-torch.ones(())]
        tm = torch.sigmoid(self.logit)
        return [torch.ones(()), tm], [tm - 1.0, -tm]

    def describe(self) -> dict:
        times, steps = self.times_steps()
        out: dict = {"times": [float(t.detach()) for t in times], "steps": [float(s.detach()) for s in steps]}
        if self.log_g_vec is not None:
            vec = self.log_g_vec.detach().exp()
            out["noise_scale"] = float(vec.mean())
            out["noise_scale_vec"] = [float(x) for x in vec.cpu().tolist()]
        else:
            out["noise_scale"] = float(self.log_g.detach().exp())
        return out


def student(model: Pi05Torch, kv, valid, pos0, eps, grid: Grid, head: SamplerHead | None, grad: bool,
            bias: torch.Tensor | None = None):
    times, steps = grid.times_steps()
    b, s = eps.shape[:2]
    x = eps * grid.noise_scale_tensor()
    hid = None
    with torch.set_grad_enabled(grad):
        for k, (t, h) in enumerate(zip(times, steps)):
            tt = t.to(eps.device).expand(b, s)
            last = k == len(times) - 1
            out = model.velocity(kv, valid, pos0, x, tt, bias=bias, return_hidden=last)
            v, hid = out if last else (out, None)
            x = x + h.to(eps.device) * v
    return x if head is None else head(hid, x, eps)


def loss_fn(pred, target, robot: int, w_first: int = 8, tail_weight: float = 0.25,
            dim_w: torch.Tensor | None = None):
    w = torch.full((pred.shape[-2],), tail_weight, device=pred.device)
    w[:w_first] = 1.0
    sq = (pred[..., :robot] - target[..., :robot]).pow(2)
    if dim_w is not None:
        sq = sq * dim_w.to(pred.device, sq.dtype)
    err = sq.mean(-1)  # [B, S, H]
    return (err * w).sum(-1).mean() / w.sum()


@torch.no_grad()
def evaluate(
    model,
    frames,
    head,
    grid,
    robot: int,
    samples: int = 16,
    batch: int = 16,
    skip: int = 0,
    *,
    kv_only: frozenset[int] = frozenset(),
    tokens: str = "all",
    patches: str = "all",
    merge_vit: int | None = None,
    prop: str = "none",
    ref_model: Pi05Torch | None = None,
    ref_memo: dict | None = None,
) -> dict:
    from pi05_train import fakequant
    from pi05_vllm.sampler import get_schedule  # noqa: F401  (C4's grid by name)

    stats = {k: {"mse": [], "mean_s": [], "mean_t": [], "var_s": [], "var_t": []} for k in ("head", "plain", "c4")}
    gen = torch.Generator(device=model.device).manual_seed(1234)
    has_student_levers = tokens != "all" or patches != "all" or merge_vit is not None or prop != "none" or bool(kv_only)
    memo = {} if ref_memo is None else ref_memo
    for i in range(0, len(frames), batch):
        items = [frames[j] for j in range(i, min(i + batch, len(frames)))]
        imgs, ids, _ = collate(items)
        imgs = imgs.to(model.device)
        deployed = getattr(model, "_fq", None) is not None
        eps = torch.randn(len(items), samples, model.horizon, model.action_dim, device=model.device, generator=gen)
        if i in memo:
            target = memo[i]
        elif ref_model is not None:
            hr, posr, validr, pos0r = pack_prefix(ref_model, imgs, ids)
            kvr = ref_model.prefix(hr, posr, validr)
            target = ref_model.sample(kvr, validr, pos0r, eps, "euler10")
            memo[i] = target
        else:
            with fakequant.reference(model):  # the teacher: original weights, full depth
                hr, posr, validr, pos0r = pack_prefix(model, imgs, ids)
                kvr = model.prefix(hr, posr, validr)
                target = model.sample(kvr, validr, pos0r, eps, "euler10")
                if ref_memo is not None:
                    memo[i] = target
        if deployed or skip or has_student_levers or ref_model is not None or i in memo:
            kv, valid, pos0, exp_bias = encode_student_prefix(
                model, imgs, ids, tokens=tokens, patches=patches, merge_vit=merge_vit, prop=prop, skip=skip,
                kv_only=kv_only,
            )
        else:
            kv, valid, pos0, exp_bias = kvr, validr, pos0r, None
        outs = {"head": student(model, kv, valid, pos0, eps, grid, head, False, bias=exp_bias),
                "plain": student(model, kv, valid, pos0, eps, grid, None, False, bias=exp_bias),
                "c4": model.sample(kv, valid, pos0, eps, "warp4s070", noise_scale=1.03, bias=exp_bias)}
        t8 = target[:, :, :8, :robot]
        for k, o in outs.items():
            o8 = o[:, :, :8, :robot]
            st = stats[k]
            st["mse"].append((o8 - t8).pow(2).mean(dim=(1, 2, 3)).cpu())
            st["mean_s"].append(o8.mean(1).cpu())
            st["mean_t"].append(t8.mean(1).cpu())
            st["var_s"].append(o8.var(1).cpu())
            st["var_t"].append(t8.var(1).cpu())
    out = {}
    for k, st in stats.items():
        cat = {n: torch.cat(v) for n, v in st.items()}
        sd_t = cat["var_t"].mean(dim=(0, 1)).sqrt().clamp(min=1e-6)  # [robot]: pooled within-frame std of the teacher
        shift = ((cat["mean_s"] - cat["mean_t"]).mean(dim=(0, 1)) / sd_t).abs()  # per dim, seed-std units
        out[k] = {"mse": float(cat["mse"].mean()),
                  "spread": float((cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t).mean()),
                  "spread_min_dim": float((cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t).min()),
                  "shift_max": float(shift.max()), "shift_argmax": int(shift.argmax())}
    return out


@torch.no_grad()
def calibrate_head_on_dev(
    model: Pi05Torch,
    frames: list,
    head: SamplerHead,
    grid: Grid,
    robot: int,
    ref_memo: dict[int, torch.Tensor],
    *,
    samples: int = 16,
    batch: int = 16,
    skip: int = 0,
    kv_only: frozenset[int] = frozenset(),
    tokens: str = "all",
    patches: str = "all",
    merge_vit: int | None = None,
    prop: str = "none",
    target_spread: float = 0.995,
) -> dict:
    """Closed-form dev post-calibration of per-dim spread (`log_g_vec`) and mean shift (`head` output bias).

    Uses ONLY `dev` frames and `ref_memo` (zero test-set access). Folds cleanly into `head.pt` parameters.
    """
    head.eval()

    def _measure():
        gen = torch.Generator(device=model.device).manual_seed(1234)
        ms_l, mt_l, vs_l, vt_l = [], [], [], []
        for i in range(0, len(frames), batch):
            items = [frames[j] for j in range(i, min(i + batch, len(frames)))]
            imgs, ids, _ = collate(items)
            imgs = imgs.to(model.device)
            eps = torch.randn(len(items), samples, model.horizon, model.action_dim, device=model.device, generator=gen)
            target = ref_memo[i]
            kv, valid, pos0, exp_bias = encode_student_prefix(
                model, imgs, ids, tokens=tokens, patches=patches, merge_vit=merge_vit, prop=prop, skip=skip,
                kv_only=kv_only,
            )
            o = student(model, kv, valid, pos0, eps, grid, head, False, bias=exp_bias)
            o8, t8 = o[:, :, :8, :robot].float(), target[:, :, :8, :robot].float()
            ms_l.append(o8.mean(1).cpu())
            mt_l.append(t8.mean(1).cpu())
            vs_l.append(o8.var(1).cpu())
            vt_l.append(t8.var(1).cpu())
        ms, mt = torch.cat(ms_l), torch.cat(mt_l)
        vs, vt = torch.cat(vs_l), torch.cat(vt_l)
        sd_s = vs.mean(dim=(0, 1)).sqrt().clamp(min=1e-6)
        sd_t = vt.mean(dim=(0, 1)).sqrt().clamp(min=1e-6)
        return (ms - mt).mean(dim=(0, 1)), sd_s / sd_t, sd_t

    # 1. Two damped multiplicative updates on per-dim (or scalar) noise scale to hit target_spread (~0.995)
    for _ in range(2):
        _, ratio, _ = _measure()
        step = (target_spread / ratio.clamp(min=0.5, max=2.0)).log().clamp(-0.25, 0.25)
        if grid.log_g_vec is not None:
            grid.log_g_vec.data[:robot] += 0.85 * step.to(grid.log_g_vec.device)
        else:
            grid.log_g.data += 0.85 * float(step.mean())

    # 2. Exact per-dim output bias centering (zeroes systematic dev shift)
    bias_err, ratio_after, sd_t = _measure()
    if head.linear is not None:
        head.linear.bias.data[:robot] -= bias_err.to(head.linear.bias.device, head.linear.bias.dtype)
    elif head.out is not None:
        head.out[-1].bias.data[:robot] -= bias_err.to(head.out[-1].bias.device, head.out[-1].bias.dtype)

    bias_final, ratio_final, _ = _measure()
    return {
        "spread_before_bias": [round(float(x), 4) for x in ratio_after],
        "spread_after": [round(float(x), 4) for x in ratio_final],
        "shift_after_max": round(float((bias_final.abs() / sd_t).max()), 5),
        "bias_corr": [round(float(x), 5) for x in bias_err],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--train", default=str(ROOT / "data/droid_train"))
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--passes", type=int, choices=(1, 2), default=1)
    p.add_argument("--t-mid", type=float, default=0.5)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--learn-grid", action="store_true")
    p.add_argument("--per-dim-noise", action="store_true",
                   help="learn a per-action-dimension noise scale vector (requires --learn-grid)")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--heads", type=int, default=8, help="attention heads in SamplerHead transformer blocks")
    p.add_argument("--no-mix", action="store_true")
    p.add_argument("--blocks", type=int, default=1, help="transformer blocks across the H action rows")
    p.add_argument("--energy-weight", type=float, default=0.0,
                   help="weight on off-diagonal paired energy-distance loss against all cached teacher samples")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-frames", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0, help="stop training early after this long (0: no limit)")
    p.add_argument("--device", default="cuda", help="cpu (with --dtype float32) for smoke tests")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--teacher-cache", default=None, help="teacher targets from pi05_train/teacher_cache.py "
                   "(comma-separated, one per --train directory)")
    p.add_argument("--cache-model", default=None, help="checkpoint the caches were built with (default --model)")
    p.add_argument("--weights", default=None, help="deployed numerics: a quantisation artifact (e.g. q1v)")
    p.add_argument("--skip", type=int, default=0, help="the student's prefix at depth=skip:N")
    p.add_argument("--kv-only", default=None,
                   help="the student's prefix at depth=kv:A.B.C (default: inherit from config.json['distilled'] when --skip 0)")
    p.add_argument("--tokens", default=None, choices=("all", "pool2", "asym192", "hier128"),
                   help="image token layout (default: inherit from model config.json['distilled'], else 'all')")
    p.add_argument("--patches", default=None, choices=("all", "letterbox"),
                   help="SigLIP patch mode (default: inherit from model config.json['distilled'], else 'all')")
    p.add_argument("--merge-vit", type=int, default=None,
                   help="early SigLIP merge layer (default: inherit from model config.json['distilled'])")
    p.add_argument("--prop", default=None, choices=("none", "prefix", "expert", "both"),
                   help="proportional attention lever (default: inherit from model config.json['distilled'])")
    p.add_argument("--tail-weight", type=float, default=0.25, help="loss weight on action steps >= 8 (default 0.25)")
    p.add_argument("--whiten", action="store_true",
                   help="weight robot dims by normalized 1/sigma_d^2 seed-std units from dev reference")
    p.add_argument("--calibrate-dev", action="store_true",
                   help="post-calibrate per-dim spread (log_g_vec) and output bias on dev frames after training")
    p.add_argument("--init-head", default=None, help="warm-start SamplerHead & grid from a previously trained head.pt")
    p.add_argument("--out", required=True)
    args = p.parse_args()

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
    model = Pi05Torch(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    robot = int(model.cfg.get("robot_action_dim", 8))
    dnote = model.cfg.get("distilled") or {}
    if args.patches is None:
        args.patches = dnote.get("patches", "all")
    if args.tokens is None:
        args.tokens = dnote.get("tokens", "all")
        if args.merge_vit is None and args.tokens in ("pool2", "asym192", "hier128"):
            args.merge_vit = dnote.get("merge_vit")
        if args.prop is None and args.tokens in ("pool2", "asym192", "hier128"):
            args.prop = dnote.get("prop", "none")
    if args.prop is None:
        args.prop = "none"
    if args.kv_only is None:
        args.kv_only = "none" if args.skip else str(dnote.get("kv_only") or "none")
    if args.kv_only != "none" and args.skip:
        raise SystemExit("--kv-only and --skip cannot be combined")
    kv_only_set = (
        frozenset()
        if args.kv_only == "none"
        else LossyConfig.parse(f"depth=kv:{args.kv_only}").kv_only_layers(model.L)
    )
    if args.merge_vit is not None and args.tokens not in ("pool2", "asym192", "hier128"):
        raise SystemExit("--merge-vit requires --tokens pool2, asym192, or hier128")
    if args.prop != "none" and args.tokens not in ("pool2", "asym192", "hier128"):
        raise SystemExit("--prop requires --tokens pool2, asym192, or hier128")
    numerics = None
    if (args.weights or args.skip or kv_only_set) and not args.teacher_cache:
        raise SystemExit("--weights / --skip / --kv-only need --teacher-cache: the targets must come from the original model")
    if args.weights:
        from pi05_train import fakequant

        numerics = fakequant.install(model, args.weights)
    train = TrainSet([d for d in args.train.split(",") if d], args.model)
    cache = None
    if args.teacher_cache:
        cache = CacheSet([d for d in args.teacher_cache.split(",") if d], train, args.cache_model or args.model)
        if args.samples > cache.samples:
            raise SystemExit(f"--samples {args.samples} > the cache's {cache.samples} noises per frame")
        usable = cache.usable_indices()
        if len(usable) < len(train):
            train = torch.utils.data.Subset(train, usable)
    dev_all = eval_frames(args.dev, args.model, clean=args.eval_frames)
    dev = [dev_all[i] for i in range(len(dev_all))]
    emit({"event": "start", "train_frames": len(train), "dev_frames": len(dev), "load_s": round(time.time() - t0, 1),
          "teacher_cache": None if cache is None else {"frames": len(train), "samples": cache.samples},
          "numerics": numerics, "args": vars(args)})
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers > 0 else None)
    head = SamplerHead(model.width, model.action_dim, model.horizon, args.hidden, mix=not args.no_mix,
                       heads=args.heads, blocks=args.blocks).to(model.device)
    grid = Grid(args.passes, args.t_mid, args.noise_scale, args.learn_grid,
                per_dim_noise=args.per_dim_noise, action_dim=model.action_dim).to(model.device)
    if args.init_head:
        ck = torch.load(args.init_head, map_location="cpu", weights_only=True)
        head.load_state_dict(ck["head"])
        g_in = ck.get("grid", {})
        if args.passes == 2 and len(g_in.get("times", [])) == 2:
            tm = float(g_in["times"][1])
            with torch.no_grad():
                grid.logit.fill_(math.log(tm / (1.0 - tm)))
        if "noise_scale_vec" in g_in and g_in["noise_scale_vec"] is not None and grid.log_g_vec is not None:
            with torch.no_grad():
                grid.log_g_vec.copy_(torch.tensor(g_in["noise_scale_vec"], device=grid.log_g_vec.device).clamp_min(1e-4).log())
        elif "noise_scale" in g_in:
            with torch.no_grad():
                val = math.log(float(g_in["noise_scale"]))
                grid.log_g.fill_(val)
                if grid.log_g_vec is not None:
                    grid.log_g_vec.fill_(val)
        emit({"event": "init_head", "path": args.init_head, "grid": grid.describe()})
    params = list(head.parameters()) + ([q for q in grid.parameters() if q.requires_grad])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    clock = {"start": None}  # set when the training loop starts

    def lr_factor(s: int) -> float:
        """Warmup, then cosine to zero at --steps or, if sooner, at --max-minutes of training."""
        frac = min(s, args.steps) / args.steps
        if args.max_minutes and clock["start"] is not None:
            frac = max(frac, (time.time() - clock["start"]) / (60 * args.max_minutes))
        return min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    emit({"event": "head", "params": head.num_params(), "grid": grid.describe()})

    ref_memo: dict = {}
    ref_holder = {"model": None}
    if args.cache_model and pathlib.Path(args.cache_model).resolve() != pathlib.Path(args.model).resolve():
        ref_holder["model"] = Pi05Torch(args.cache_model, device=args.device, dtype=getattr(torch, args.dtype))

    def run_eval(step):
        head.eval()
        r = evaluate(
            model, dev, head, grid, robot, skip=args.skip, kv_only=kv_only_set,
            tokens=args.tokens, patches=args.patches, merge_vit=args.merge_vit, prop=args.prop,
            ref_model=ref_holder["model"], ref_memo=ref_memo,
        )
        head.train()
        emit({"event": "eval", "step": step, "grid": grid.describe(), **{k: v for k, v in r.items()}})

    def save(step):
        torch.save({"head": head.state_dict(), "head_config": head.config, "grid": grid.describe(),
                    "args": vars(args), "step": step, "model": args.model}, out / "head.pt")

    run_eval(0)
    if ref_holder["model"] is not None:  # ref_memo now holds every batch's teacher targets
        ref_holder["model"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sigma_w: torch.Tensor | None = None
    dim_w: torch.Tensor | None = None
    if args.whiten and ref_memo:
        with torch.no_grad():
            ref_all = torch.cat([v[:, :, :8, :robot].float().cpu() for v in ref_memo.values()], dim=0)
            sigma_w = ref_all.var(dim=1).mean(dim=(0, 1)).sqrt().clamp(min=1e-3).to(model.device)
            dim_w = 1.0 / sigma_w.pow(2)
            dim_w = dim_w / dim_w.mean()
            emit({"event": "whiten", "sigma": [round(float(x), 5) for x in sigma_w.cpu()],
                  "dim_w": [round(float(x), 3) for x in dim_w.cpu()]})
    step, t_start, seen = 0, time.time(), 0
    clock["start"] = t_start
    while step < args.steps:
        for imgs, ids, metas in loader:
            with torch.no_grad():
                kv, valid, pos0, exp_bias = encode_student_prefix(
                    model, imgs.to(model.device, non_blocking=True), ids,
                    tokens=args.tokens, patches=args.patches, merge_vit=args.merge_vit, prop=args.prop,
                    skip=args.skip, kv_only=kv_only_set,
                )
                if cache is None:
                    eps = torch.randn(len(ids), args.samples, model.horizon, model.action_dim, device=model.device)
                    target = model.sample(kv, valid, pos0, eps, "euler10", bias=exp_bias)
                    fin_all = target
                    pick = torch.arange(args.samples)
                else:  # a fresh subset of the frame's cached noises each step
                    ns = [m["n"] for m in metas]
                    pts, _, fin = cache.trajectory(ns)
                    pick = torch.randperm(cache.samples)[: args.samples]
                    eps = pts[:, pick, 0].to(model.device, non_blocking=True)  # x_0 = the noise
                    target = fin[:, pick].to(model.device, non_blocking=True)
                    fin_all = fin.to(model.device, non_blocking=True)
            pred = student(model, kv, valid, pos0, eps, grid, head, grad=args.learn_grid, bias=exp_bias)
            loss = loss_fn(pred, target, robot, tail_weight=args.tail_weight, dim_w=dim_w)
            if args.energy_weight > 0:
                from pi05_train.train_distill import energy_distance

                ex_s = pred[:, :, :8, :robot].float()
                ex_y = fin_all[:, :, :8, :robot].float()
                if sigma_w is not None:
                    ex_s, ex_y = ex_s / sigma_w, ex_y / sigma_w
                loss = loss + args.energy_weight * energy_distance(ex_s, ex_y, pair=pick).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += len(ids)
            if step % 50 == 0:
                dt = time.time() - t_start
                emit({"event": "train", "step": step, "loss": float(loss), "lr": sched.get_last_lr()[0],
                      "frames_per_s": round(seen / dt, 1), "grid": grid.describe()})
            if step % args.eval_every == 0 or step == args.steps:
                run_eval(step)
                save(step)
            if step >= args.steps or (args.max_minutes and time.time() - t_start > 60 * args.max_minutes):
                break
        if args.max_minutes and time.time() - t_start > 60 * args.max_minutes:
            run_eval(step)
            save(step)
            break
    if args.calibrate_dev and ref_memo:
        cal = calibrate_head_on_dev(
            model, dev, head, grid, robot, ref_memo, skip=args.skip, kv_only=kv_only_set,
            tokens=args.tokens, patches=args.patches, merge_vit=args.merge_vit, prop=args.prop,
        )
        emit({"event": "calibrate_dev", "step": step, **cal})
        run_eval(step)
        save(step)
    emit({"event": "done", "steps": step, "minutes": round((time.time() - t_start) / 60, 1),
          "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None})


if __name__ == "__main__":
    main()
