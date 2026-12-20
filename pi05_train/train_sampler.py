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

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.data import collate, eval_frames  # noqa: E402
from pi05_train.distill import CacheSet, TrainSet  # noqa: E402
from pi05_train.heads import SamplerHead  # noqa: E402
from pi05_train.model import Pi05Torch, pack_prefix  # noqa: E402


class Grid(torch.nn.Module):
    """K-pass grid from t = 1: t_mid (K = 2) as a sigmoid parameter, and a noise scale."""

    def __init__(self, passes: int, t_mid: float, noise_scale: float, learn: bool):
        super().__init__()
        self.passes = passes
        self.logit = torch.nn.Parameter(torch.tensor(math.log(t_mid / (1 - t_mid))), requires_grad=learn)
        self.log_g = torch.nn.Parameter(torch.tensor(math.log(noise_scale)), requires_grad=learn)

    def times_steps(self):
        if self.passes == 1:
            return [torch.ones(())], [-torch.ones(())]
        tm = torch.sigmoid(self.logit)
        return [torch.ones(()), tm], [tm - 1.0, -tm]

    def describe(self) -> dict:
        times, steps = self.times_steps()
        return {"times": [float(t.detach()) for t in times], "steps": [float(s.detach()) for s in steps],
                "noise_scale": float(self.log_g.detach().exp())}


def student(model: Pi05Torch, kv, valid, pos0, eps, grid: Grid, head: SamplerHead | None, grad: bool,
            bias: torch.Tensor | None = None):
    times, steps = grid.times_steps()
    b, s = eps.shape[:2]
    x = eps * grid.log_g.exp()
    hid = None
    with torch.set_grad_enabled(grad):
        for k, (t, h) in enumerate(zip(times, steps)):
            tt = t.to(eps.device).expand(b, s)
            last = k == len(times) - 1
            out = model.velocity(kv, valid, pos0, x, tt, bias=bias, return_hidden=last)
            v, hid = out if last else (out, None)
            x = x + h.to(eps.device) * v
    return x if head is None else head(hid, x, eps)


def loss_fn(pred, target, robot: int, w_first: int = 8, tail_weight: float = 0.25):
    w = torch.full((pred.shape[-2],), tail_weight, device=pred.device)
    w[:w_first] = 1.0
    err = (pred[..., :robot] - target[..., :robot]).pow(2).mean(-1)  # [B, S, H]
    return (err * w).sum(-1).mean() / w.sum()


@torch.no_grad()
def evaluate(model, frames, head, grid, robot: int, samples: int = 16, batch: int = 16, skip: int = 0) -> dict:
    from pi05_train import fakequant
    from pi05_vllm.sampler import get_schedule  # noqa: F401  (C4's grid by name)

    stats = {k: {"mse": [], "mean_s": [], "mean_t": [], "var_s": [], "var_t": []} for k in ("head", "plain", "c4")}
    gen = torch.Generator(device=model.device).manual_seed(1234)
    for i in range(0, len(frames), batch):
        items = [frames[j] for j in range(i, min(i + batch, len(frames)))]
        imgs, ids, _ = collate(items)
        imgs = imgs.to(model.device)
        deployed = getattr(model, "_fq", None) is not None
        with fakequant.reference(model):  # the teacher: original weights, full depth
            h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
            kv = kv_ref = model.prefix(h, pos, valid)
            eps = torch.randn(len(items), samples, model.horizon, model.action_dim, device=model.device, generator=gen)
            target = model.sample(kv_ref, valid, pos0, eps, "euler10")
        if deployed:
            h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
        if deployed or skip:
            kv = model.prefix(h, pos, valid, skip=skip)
        outs = {"head": student(model, kv, valid, pos0, eps, grid, head, False),
                "plain": student(model, kv, valid, pos0, eps, grid, None, False),
                "c4": model.sample(kv, valid, pos0, eps, "warp4s070", noise_scale=1.03)}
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
        sd_t = cat["var_t"].mean(dim=(0, 1)).sqrt()  # [robot]: pooled within-frame std of the teacher
        shift = ((cat["mean_s"] - cat["mean_t"]).mean(dim=(0, 1)) / sd_t).abs()  # per dim, seed-std units
        out[k] = {"mse": float(cat["mse"].mean()),
                  "spread": float((cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t).mean()),
                  "spread_min_dim": float((cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t).min()),
                  "shift_max": float(shift.max()), "shift_argmax": int(shift.argmax())}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--train", default=str(ROOT / "data/droid_train"))
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--passes", type=int, choices=(1, 2), default=1)
    p.add_argument("--t-mid", type=float, default=0.5)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--learn-grid", action="store_true")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--no-mix", action="store_true")
    p.add_argument("--blocks", type=int, default=1, help="transformer blocks across the H action rows")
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
    p.add_argument("--tail-weight", type=float, default=0.25, help="loss weight on action steps >= 8 (default 0.25)")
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
    numerics = None
    if (args.weights or args.skip) and not args.teacher_cache:
        raise SystemExit("--weights / --skip need --teacher-cache: the targets must come from the original model")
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
                       blocks=args.blocks).to(model.device)
    grid = Grid(args.passes, args.t_mid, args.noise_scale, args.learn_grid).to(model.device)
    if args.init_head:
        ck = torch.load(args.init_head, map_location="cpu", weights_only=True)
        head.load_state_dict(ck["head"])
        g_in = ck.get("grid", {})
        if args.passes == 2 and len(g_in.get("times", [])) == 2:
            tm = float(g_in["times"][1])
            with torch.no_grad():
                grid.logit.fill_(math.log(tm / (1.0 - tm)))
        if "noise_scale" in g_in:
            with torch.no_grad():
                grid.log_g.fill_(math.log(float(g_in["noise_scale"])))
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

    def run_eval(step):
        head.eval()
        r = evaluate(model, dev, head, grid, robot, skip=args.skip)
        head.train()
        emit({"event": "eval", "step": step, "grid": grid.describe(), **{k: v for k, v in r.items()}})

    def save(step):
        torch.save({"head": head.state_dict(), "head_config": head.config, "grid": grid.describe(),
                    "args": vars(args), "step": step, "model": args.model}, out / "head.pt")

    run_eval(0)
    step, t_start, seen = 0, time.time(), 0
    clock["start"] = t_start
    while step < args.steps:
        for imgs, ids, metas in loader:
            with torch.no_grad():
                h, pos, valid, pos0 = pack_prefix(model, imgs.to(model.device, non_blocking=True), ids)
                kv = model.prefix(h, pos, valid, skip=args.skip)
                if cache is None:
                    eps = torch.randn(len(ids), args.samples, model.horizon, model.action_dim, device=model.device)
                    target = model.sample(kv, valid, pos0, eps, "euler10")
                else:  # a fresh subset of the frame's cached noises each step
                    ns = [m["n"] for m in metas]
                    pts, _, fin = cache.trajectory(ns)
                    pick = torch.randperm(cache.samples)[: args.samples]
                    eps = pts[:, pick, 0].to(model.device, non_blocking=True)  # x_0 = the noise
                    target = fin[:, pick].to(model.device, non_blocking=True)
            pred = student(model, kv, valid, pos0, eps, grid, head, grad=args.learn_grid)
            loss = loss_fn(pred, target, robot, tail_weight=args.tail_weight)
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
    emit({"event": "done", "steps": step, "minutes": round((time.time() - t_start) / 60, 1),
          "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None})


if __name__ == "__main__":
    main()
