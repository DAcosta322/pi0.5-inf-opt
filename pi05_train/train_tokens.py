#!/usr/bin/env python
"""T2: a learned prefix-token compressor (pi05_train/heads.py TokenCompressor) distilled from the full prefix.

  scripts/gpu_submit.sh --time 03:00:00 --name t2 python -m pi05_train.train_tokens --pool 2,2 --out results/train/t2_p22

Teacher: SigLIP on all 512 patches, the full prefix (512 image rows + prompt) and openpi's 10-step sampler from eps;
one trajectory per noise gives the 10 points (x_t, t) it visits with the teacher's velocity and final normalised
expert hidden state at each. Student: SigLIP on the compressor's patches (all 256 per camera, or with --letterbox the
160 content patches of 180x320 frames), the compressor, the prefix over its rows + the prompt (gradient through the
frozen Gemma with layer checkpointing), then the expert at --points of the teacher's points per noise.
Loss: velocity MSE on the robot dims (actions 0-7 weight 1, the rest 0.25) + --hidden-weight x the MSE of the final
hidden state relative to its variance.
Eval (step 0 = the untrained pooling baseline, then every --eval-every steps): the first --eval-frames clean frames of
data/droid101_dev.npz, 16 fixed noises, euler10 on the compressed prefix against the teacher on the same noise:
error, spread ratio and the largest mean shift in seed-std units (R1-style rows).
Defaults (2x2 cells, top-left positions, no attention bias) make the result a drop-in for the fast lane's
compress=<run name> lever (with tokens=pool2); with --layout, for tokens=learned,compress=<run name>.
  scripts/gpu_submit.sh --time 03:00:00 --name t2 python -m pi05_train.train_tokens --layout c1x1p3x2 --out ...
--teacher-cache DIR (pi05_train/teacher_cache.py): the teacher's trajectory points and velocities come from the cache
(--samples of its noises per frame, drawn each step), so a step runs SigLIP and the student only; the cache holds no
hidden states, so the hidden-state term is off (--hidden-weight is ignored).
Writes <out>/compressor.pt (state dict, config, args) and <out>/log.jsonl.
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

from pi05_train.data import DroidEvalFrames, DroidTrainFrames, collate  # noqa: E402
from pi05_train.heads import TokenCompressor  # noqa: E402
from pi05_train.model import Pi05Torch, assemble, pack_prefix  # noqa: E402
from pi05_vllm.flow import flow_timesteps  # noqa: E402


def student_prefix(model: Pi05Torch, comp: TokenCompressor, imgs: torch.Tensor, ids, teacher_rows=None,
                   checkpoint: bool = False):
    """Compressed prefix: (kv, valid, bias, pos0). teacher_rows [B, 512, 2048]: reuse the teacher's SigLIP output
    when the compressor keeps every patch."""
    b = imgs.shape[0]
    with torch.no_grad():
        if comp.n_in == 256 and teacher_rows is not None:
            tok = teacher_rows.view(b, comp.cams, 256, -1)
        else:
            tok = model.vision(imgs.flatten(0, 1), comp.patches).view(b, comp.cams, comp.n_in, -1)
    rows, ipos, ibias = comp(tok)
    h, pos, valid, bias, pos0 = assemble(model, rows, ipos, ibias, ids, comp.cams)
    kv = model.prefix(h, pos, valid, bias=bias, checkpoint=checkpoint)
    return kv, valid, bias, pos0


def cached_targets(cache, ns, samples: int, points: int, device):
    """(x_sel [B, S*J, H, A], t_sel [B, S*J], v_t [B, S*J, H, A]) at `points` of the teacher's 10 points for `samples`
    of each frame's cached noises, in the order of the teacher branch of main()."""
    pts, vel, _ = cache.trajectory(ns)
    b = len(ns)
    pick = torch.randperm(cache.samples)[:samples]
    sel = torch.randperm(len(cache.times))[:points]
    x_sel = pts[:, pick][:, :, sel].flatten(1, 2).to(device, non_blocking=True)
    v_t = vel[:, pick][:, :, sel].flatten(1, 2).to(device, non_blocking=True)
    t_sel = torch.tensor([cache.times[k] for k in sel.tolist()], device=device).repeat(samples).expand(b, -1)
    return x_sel, t_sel, v_t


def weighted_mse(pred, target, robot: int, w_first: int = 8):
    w = torch.full((pred.shape[-2],), 0.25, device=pred.device)
    w[:w_first] = 1.0
    err = (pred[..., :robot].float() - target[..., :robot].float()).pow(2).mean(-1)
    return (err * w).sum(-1).mean() / w.sum()


@torch.no_grad()
def evaluate(model, comp, frames, robot: int, samples: int = 16, batch: int = 8) -> dict:
    acc = {"mse": [], "mean_s": [], "mean_t": [], "var_s": [], "var_t": []}
    gen = torch.Generator(device=model.device).manual_seed(4321)
    for i in range(0, len(frames), batch):
        items = frames[i: i + batch]
        imgs, ids, _ = collate(items)
        imgs = imgs.to(model.device)
        h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
        kv = model.prefix(h, pos, valid)
        eps = torch.randn(len(items), samples, model.horizon, model.action_dim, device=model.device, generator=gen)
        target = model.sample(kv, valid, pos0, eps, "euler10")
        kv_s, valid_s, bias_s, pos0_s = student_prefix(model, comp, imgs, ids, h[:, :512])
        out = model.sample(kv_s, valid_s, pos0_s, eps, "euler10", bias=bias_s)
        o8, t8 = out[:, :, :8, :robot], target[:, :, :8, :robot]
        acc["mse"].append((o8 - t8).pow(2).mean(dim=(1, 2, 3)).cpu())
        acc["mean_s"].append(o8.mean(1).cpu())
        acc["mean_t"].append(t8.mean(1).cpu())
        acc["var_s"].append(o8.var(1).cpu())
        acc["var_t"].append(t8.var(1).cpu())
    cat = {k: torch.cat(v) for k, v in acc.items()}
    sd_t = cat["var_t"].mean(dim=(0, 1)).sqrt()
    shift = ((cat["mean_s"] - cat["mean_t"]).mean(dim=(0, 1)) / sd_t).abs()
    ratio = cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t
    per_frame = (cat["mean_s"] - cat["mean_t"]).abs().div(sd_t).amax(dim=(1, 2))  # worst |shift| per frame
    return {"mse": float(cat["mse"].mean()), "spread": float(ratio.mean()), "spread_min_dim": float(ratio.min()),
            "shift_max": float(shift.max()), "shift_argmax": int(shift.argmax()),
            "frame_shift_p95": float(per_frame.quantile(0.95))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--train", default=str(ROOT / "data/droid_train"))
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--pool", default="2,2", help="pool_h,pool_w grid cells per output token")
    p.add_argument("--letterbox", action="store_true", help="SigLIP and the compressor see the 160 content patches")
    p.add_argument("--layout", default=None,
                   help="cells c<h>x<w>p<h>x<w> over all patches: content rows / padding bands (pi05_vllm/addons.py "
                        "layout_cells; lever tokens=learned); replaces --pool")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--positions", default="topleft", choices=("topleft", "mean"),
                   help="cell RoPE positions (topleft: the fast lane's pool2)")
    p.add_argument("--size-bias", action="store_true",
                   help="add log(cell size) to the cells' attention logits (the fast lane cannot run this yet)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--points", type=int, default=3, help="teacher trajectory points per noise the student is fit at")
    p.add_argument("--hidden-weight", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-frames", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--teacher-cache", default=None, help="teacher targets from pi05_train/teacher_cache.py")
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
    train = DroidTrainFrames(args.train, args.model)
    cache = None
    if args.teacher_cache:
        from pi05_train.teacher_cache import TeacherCache

        cache = TeacherCache(args.teacher_cache, train, args.model)
        if args.samples > cache.samples:
            raise SystemExit(f"--samples {args.samples} > the cache's {cache.samples} noises per frame")
        if cache.frames < len(train):
            train = torch.utils.data.Subset(train, range(cache.frames))
        args.hidden_weight = 0.0  # no hidden states in the cache
    dev_set = DroidEvalFrames(args.dev, args.model, clean=args.eval_frames, per_kind=0)
    dev = [dev_set[i] for i in range(len(dev_set))]
    ph, pw = (int(x) for x in args.pool.split(","))
    if args.layout and args.letterbox:
        raise SystemExit("--layout covers all patch rows; drop --letterbox")
    comp = TokenCompressor(rows=(3, 13) if args.letterbox else (0, 16), pool=(ph, pw), width=args.width,
                           layers=args.layers, positions=args.positions, size_bias=args.size_bias,
                           layout=args.layout).to(model.device)
    emit({"event": "start", "train_frames": len(train), "dev_frames": len(dev), "load_s": round(time.time() - t0, 1),
          "compressor_params": comp.num_params(), "tokens_per_camera": comp.k, "siglip_patches_per_camera": comp.n_in,
          "teacher_cache": None if cache is None else {"frames": cache.frames, "samples": cache.samples},
          "args": vars(args)})
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers > 0 else None)
    opt = torch.optim.AdamW(comp.parameters(), lr=args.lr, weight_decay=0.01)
    clock = {"start": None}  # set when the training loop starts

    def lr_factor(s: int) -> float:
        """Warmup, then cosine to zero at --steps or, if sooner, at --max-minutes of training."""
        frac = min(s, args.steps) / args.steps
        if args.max_minutes and clock["start"] is not None:
            frac = max(frac, (time.time() - clock["start"]) / (60 * args.max_minutes))
        return min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    times = flow_timesteps(10)

    def run_eval(step):
        comp.eval()
        r = evaluate(model, comp, dev, robot)
        comp.train()
        emit({"event": "eval", "step": step, **r})

    def save(step):
        torch.save({"compressor": comp.state_dict(), "config": comp.config, "args": vars(args), "step": step,
                    "model": args.model}, out / "compressor.pt")

    run_eval(0)
    step, t_start, seen, stop = 0, time.time(), 0, False
    clock["start"] = t_start
    while not stop:
        for imgs, ids, metas in loader:
            imgs = imgs.to(model.device, non_blocking=True)
            b, s = len(ids), args.samples
            with torch.no_grad():
                h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
                if cache is not None:  # the teacher's points and velocities from the cache
                    x_sel, t_sel, v_t = cached_targets(cache, [m["n"] for m in metas], s, args.points, model.device)
                    h_t = None
                else:
                    kv = model.prefix(h, pos, valid)
                    x = torch.randn(b, s, model.horizon, model.action_dim, device=model.device)
                    xs, vs, hs = [], [], []
                    for t in times:
                        v, hid = model.velocity(kv, valid, pos0, x, torch.full((b, s), t, device=model.device),
                                                return_hidden=True)
                        xs.append(x)
                        vs.append(v)
                        hs.append(hid)
                        x = x + (-0.1) * v
                    sel = torch.randperm(len(times))[: args.points].tolist()
                    x_sel = torch.stack([xs[k] for k in sel], 2).flatten(1, 2)  # [B, S*J, H, A]
                    t_sel = torch.tensor([times[k] for k in sel], device=model.device).repeat(s).expand(b, -1)
                    v_t = torch.stack([vs[k] for k in sel], 2).flatten(1, 2)
                    h_t = torch.stack([hs[k] for k in sel], 2).flatten(1, 2)
            kv_s, valid_s, bias_s, pos0_s = student_prefix(model, comp, imgs, ids, h[:, :512], checkpoint=True)
            v_s, h_s = model.velocity(kv_s, valid_s, pos0_s, x_sel, t_sel, bias=bias_s, return_hidden=True)
            loss_v = weighted_mse(v_s, v_t, robot)
            loss_h = (torch.zeros((), device=model.device) if h_t is None
                      else (h_s.float() - h_t.float()).pow(2).mean() / h_t.float().var())
            loss = loss_v + args.hidden_weight * loss_h
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += b
            if step % 50 == 0:
                emit({"event": "train", "step": step, "loss_v": float(loss_v), "loss_h": float(loss_h),
                      "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                      "frames_per_s": round(seen / (time.time() - t_start), 2)})
            over = args.max_minutes and time.time() - t_start > 60 * args.max_minutes
            if step % args.eval_every == 0 or step >= args.steps or over:
                run_eval(step)
                save(step)
            if step >= args.steps or over:
                stop = True
                break
    emit({"event": "done", "steps": step, "minutes": round((time.time() - t_start) / 60, 1),
          "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None})


if __name__ == "__main__":
    main()
