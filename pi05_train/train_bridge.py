#!/usr/bin/env python
"""Train the prepared track's network (pi05_train/bridge.py) and the action expert's LoRA, 2026-12-16.

Per training frame the policy sees the frame one step (1/15 s) earlier through the full prefix (no gradient) and the newest
frame through the fast path; the targets are the original model's cached 10-step samples on the *newest* frame
(pi05_train/teacher_cache.py), for the same noises. Loss as a8_k1's: MSE on the robot dims plus the energy distance to all
cached samples, weight 0.1. Needs scripts/fetch_droid_prev.py's data/<set>_prev beside every --train directory and --dev file.

  python -m pi05_train.train_bridge --init-adapter results/train/a8_k1/adapter.pt --max-minutes 120 --out results/train/b1

b3's options: --aug P changes the newest images of a share P of the frames (augment()) while the earlier frame stays as it was;
their targets are the original model's 10 steps on the changed images, computed in the step. --far P takes the earlier images
of a share P of the frames from --far-lag steps back (data/<set>_prev<N>), so that more has moved; the prompt's state stays the
predicted one. --init-bridge continues from another run's averaged weights with a fresh schedule.

Dev evaluation (event "eval", R1's energy coefficient as train_distill.evaluate): the trained policy; "blind": the same with
the earlier frame given as the newest one too, i.e. what it scores without news; "news_" (--eval-news N): N frames of each of
R1's perturbation kinds, applied to the newest frame only. Saves <out>/bridge.pt; a rerun with
--auto-resume continues from it.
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

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.bridge import Bridge, BridgeConfig  # noqa: E402
from pi05_train.data import PromptIds, _jpeg  # noqa: E402
from pi05_train.distill import CacheSet, LoRA, TrainSet, lora_targets  # noqa: E402
from pi05_train.model import Pi05Torch, pack_prefix  # noqa: E402
from pi05_train.train_distill import WeightAverage, energy_coefficient, energy_distance, weighted_mse  # noqa: E402
from pi05_vllm.openpi_compat import predict_state, resize_with_pad  # noqa: E402


class Pairs(torch.utils.data.Dataset):
    """(newest images [2, 224, 224, 3], earlier images, earlier prompt ids, newest state, earlier state, n) for TrainSet's
    global index n. A shard without its _prev file is left out (usable()). predict: the earlier prompt holds the state
    extrapolated from the two frames before the newest one (<dir>_hist, scripts/fetch_droid_hist.py).
    far, far_lag: a share of the items takes its earlier images and state from far_lag steps back (<dir>_prev<far_lag>);
    needs predict, so that the prompt does not depend on that frame."""

    def __init__(self, dirs: list[str], model_dir, predict: bool = False, far: float = 0.0, far_lag: int = 4):
        self.train, self.model_dir, self._ids, self.predict = TrainSet(dirs, model_dir), model_dir, None, predict
        if far and not predict:
            raise ValueError("far needs predict: the earlier prompt must not hold the far frame's state")
        self.far, self.prev, self.back = far, [], []
        for d, s in zip(dirs, self.train.sets):
            stems = list(dict.fromkeys(int(str(p["source"][0]).split("tfrecord-")[1][:5]) for p in s.parts))
            files = [pathlib.Path(str(d).rstrip("/") + "_prev") / f"{x:05d}.npz" for x in stems]
            parts = []
            for f, p in zip(files, s.parts, strict=True):
                if not f.exists():
                    parts.append(None)
                    continue
                with np.load(f) as z:
                    q = {k: z[k] for k in z.files}
                if predict:
                    with np.load(str(f).replace("_prev/", "_hist/")) as z:
                        q["hist"], src = z["state"], z["source"]
                    if list(src) != list(p["source"]):
                        raise ValueError(f"{f}: its _hist file has other rows")
                if list(q["source"]) != list(p["source"]):
                    raise ValueError(f"{f}: other rows than its shard")
                parts.append(q)
            self.prev.append(parts)
            back = []
            for f, p in zip(files, s.parts, strict=True):
                f = pathlib.Path(str(f).replace("_prev/", f"_prev{far_lag}/"))
                if not far or not f.exists():
                    back.append(None)
                    continue
                with np.load(f) as z:
                    back.append({k: z[k] for k in z.files})
                if list(back[-1]["source"]) != list(p["source"]):
                    raise ValueError(f"{f}: other rows than its shard")
            self.back.append(back)
        if far and not any(b is not None for parts in self.back for b in parts):
            raise ValueError(f"far: no _prev{far_lag} files (scripts/fetch_droid_prev.py --lag {far_lag})")

    def usable(self, indices) -> list[int]:
        out = []
        for n in indices:
            k, i = self.train.locate(n)
            if self.prev[k][self.train.sets[k].index[i][0]] is not None:
                out.append(n)
        return out

    def __len__(self) -> int:
        return len(self.train)

    def __getitem__(self, n: int):
        if self._ids is None:
            self._ids = PromptIds(self.model_dir)
        k, i = self.train.locate(n)
        part, row = self.train.sets[k].index[i]
        new, near = self.train.sets[k].parts[part], self.prev[k][part]
        back = self.back[k][part]
        old = back if back is not None and float(torch.rand(())) < self.far else near
        return pair_item(self._ids, str(new["prompt"][row]), *(
            (np.stack([resize_with_pad(_jpeg(p["ext_jpeg"], p["ext_off"], row)),
                       resize_with_pad(_jpeg(p["wrist_jpeg"], p["wrist_off"], row))]),
             np.concatenate([p["joint"][row], p["gripper"][row]])) for p in (new, old)), n,
            hist=near["hist"][row] if self.predict else None)


def pair_item(ids: PromptIds, prompt: str, new: tuple, old: tuple, n, hist: np.ndarray | None = None):
    """(images, state) of the newest and the earlier frame -> a batch item; "ids": the earlier frame's prompt (what Gemma
    saw), "ids_new": the newest frame's (for the reference). hist: the states of frames t, t - 1, t - 2, ...: the earlier
    prompt then holds the state predicted from t - 1 and t - 2 (never t's)."""
    pred = old[1] if hist is None else predict_state(hist[1], hist[2])
    norm = [np.clip(np.asarray(ids.stats["state"].normalize(np.asarray(s, np.float64)), np.float32)[:8], -2, 2)
            for s in (new[1], old[1], pred)]
    return {"new": new[0], "old": old[0], "ids": ids(prompt, pred), "ids_new": ids(prompt, new[1]),
            "s_new": norm[0], "s_old": norm[1], "s_pred": norm[2], "n": n}


def eval_pairs(data: str | pathlib.Path, model_dir, clean: int, per_kind: int = 0, perturb_old: bool = True,
               predict: bool = False, kinds: tuple[str, ...] | None = None, with_clean: bool = True, stride: int = 4) -> list:
    """R1's frames (scripts/r1_sample.frame_set: clean, then perturbed) with their predecessors from <data>_prev.npz.
    A perturbed frame's predecessor gets the same perturbation (a lasting change), or none with perturb_old=False (a change
    that appears with the newest frame). kinds, with_clean, stride: as frame_set's (a scene kind never touches the predecessor)."""
    import zlib

    from pi05_vllm.perturb import SCENE_KINDS, perturb_observation
    from scripts.r1_sample import frame_set

    data, ids = pathlib.Path(data), PromptIds(model_dir)
    items, frames, _ = frame_set(str(data), clean, per_kind, kinds, with_clean, stride)
    with np.load(data.with_name(data.stem + "_prev.npz")) as z:
        prev = {k: z[k] for k in z.files}
    with np.load(data) as z:
        if list(z["source"]) != list(prev["source"]):
            raise ValueError(f"{data}: its _prev file has other rows")
    hist = None
    if predict:
        with np.load(data.with_name(data.stem + "_hist.npz")) as z:
            hist = z["state"]
            if list(z["source"]) != list(prev["source"]):
                raise ValueError(f"{data}: its _hist file has other rows")

    def split(obs):
        return (np.stack([resize_with_pad(np.asarray(obs["observation/exterior_image_1_left"])),
                          resize_with_pad(np.asarray(obs["observation/wrist_image_left"]))]),
                np.concatenate([np.asarray(obs["observation/joint_position"], np.float64),
                                np.asarray(obs["observation/gripper_position"], np.float64).reshape(-1)]))

    out = []
    for n, (obs, kind, i, episode) in enumerate(items):
        old = {**frames[i], "observation/exterior_image_1_left": _jpeg(prev["ext_jpeg"], prev["ext_off"], i),
               "observation/wrist_image_left": _jpeg(prev["wrist_jpeg"], prev["wrist_off"], i),
               "observation/joint_position": prev["joint"][i], "observation/gripper_position": prev["gripper"][i]}
        if kind != "clean" and perturb_old and kind not in SCENE_KINDS:
            old = perturb_observation(old, kind, zlib.crc32(f"{kind}:{i}".encode()))
        out.append({**pair_item(ids, obs["prompt"], split(obs), split(old), n, None if hist is None else hist[i]),
                    "kind": kind, "frame": i, "episode": episode})
    return out


def scene_pairs(data: str | pathlib.Path, model_dir, clean: int, per_kind: int, kind: str, lag: int = 7, stride: int = 4) -> list:
    """The scene-change arms of 2026-12-19, apart from R1's perturbations; frames: every stride-th clean frame, the first per_kind (4 and
    128: R1's picks, one per episode; since that afternoon 1 and 512, all the clean frames: at 128 even the null failed R1's mean shift).
      jump   the earlier frame's images are those `lag` steps (lag / 15 s) before the newest frame's instead of 1 (<data>_prev<lag>.npz);
             its states, prompt and prediction are the clean pair's: the scene jumps, the robot's state does not. The newest frame is the
             clean one, so R1's clean samples (item = frame index) are its reference, null and fallback.
      paste  the newest frame with something pasted in (pi05_vllm/perturb.paste_observation), the earlier frame clean: a frame set of its
             own (scripts/r1_sample.py --kinds paste --no-clean), whose samples are indexed by the position in it."""
    data = pathlib.Path(data)
    if kind == "paste":
        return eval_pairs(data, model_dir, clean, per_kind, perturb_old=False, predict=True, kinds=("paste",), with_clean=False,
                          stride=stride)
    if kind != "jump":
        raise ValueError(f"scene arm {kind!r}: jump or paste")
    pairs = eval_pairs(data, model_dir, clean, 0, predict=True)
    with np.load(data.with_name(f"{data.stem}_prev{lag}.npz")) as z:
        far = {k: z[k] for k in ("ext_jpeg", "ext_off", "wrist_jpeg", "wrist_off", "source")}
    with np.load(data) as z:
        if list(z["source"]) != list(far["source"]):
            raise ValueError(f"{data}: its _prev{lag} file has other rows")
    out = []
    for f in list(range(0, len(pairs), stride))[:per_kind]:
        it, i = pairs[f], pairs[f]["frame"]
        old = np.stack([resize_with_pad(_jpeg(far["ext_jpeg"], far["ext_off"], i)), resize_with_pad(_jpeg(far["wrist_jpeg"], far["wrist_off"], i))])
        out.append({**it, "old": old, "kind": "jump"})
    return out


def collate(items) -> dict:
    out = {k: torch.from_numpy(np.stack([it[k] for it in items])) for k in ("new", "old", "s_new", "s_old", "s_pred")}
    return {**out, **{k: [it[k] for it in items] for k in ("ids", "ids_new", "n")}}


def to_device(batch: dict, dev) -> dict:
    return {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def augment(x: torch.Tensor, share: float, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, C, 224, 224, 3] uint8 -> (the same with a share of the frames changed: exposure, contrast, noise, a shift and a
    covered patch, drawn per camera; the frames that were changed, bool [B]). The letterbox rows stay black."""
    b, c = x.shape[:2]
    y = x.flatten(0, 1).float()
    n, dev = y.shape[0], x.device

    def u(lo, hi):
        return torch.rand(n, device=dev, generator=gen) * (hi - lo) + lo

    black = (y.amax(dim=(2, 3)) == 0)[:, :, None, None]
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    z = (y - mean) * u(0.6, 1.4)[:, None, None, None] + mean * u(0.65, 1.35)[:, None, None, None]
    z = z + torch.randn(z.shape, device=dev, generator=gen) * u(0, 6)[:, None, None, None]
    theta, scale = torch.zeros(n, 2, 3, device=dev), u(0.88, 1.06)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = scale, scale, u(-0.1, 0.1), u(-0.1, 0.1)
    move = u(0, 1) < 0.5
    grid = F.affine_grid(theta, (n, 3, *x.shape[2:4]), align_corners=False)
    w = F.grid_sample(z.permute(0, 3, 1, 2), grid, align_corners=False, padding_mode="border").permute(0, 2, 3, 1)
    z = torch.where(move[:, None, None, None], w, z)
    cover = (u(0, 1) < 0.3).tolist()
    box = torch.stack([u(50, 140), u(0, 170), u(20, 55)], 1).long().tolist()
    for i, on in enumerate(cover):
        if on:
            t, l, s = box[i]
            z[i, t: t + s, l: l + s] = torch.rand(3, device=dev, generator=gen) * 255
    z = torch.where(black, torch.zeros_like(z), z).clamp(0, 255)
    use = torch.rand(b, device=dev, generator=gen) < share
    pick = use.repeat_interleave(c)[:, None, None, None]
    return torch.where(pick, z, y).round().to(torch.uint8).view_as(x), use


@torch.no_grad()
def teach(m: Pi05Torch, imgs: torch.Tensor, ids: list[list[int]], eps: torch.Tensor) -> torch.Tensor:
    """The original model's 10-step samples on these images from the noises eps [B, S, H, A], as the teacher cache's."""
    with plain(m) as t:
        h, pos, valid, pos0 = pack_prefix(t, imgs, ids)
        return t.sample(t.prefix(h, pos, valid), valid, pos0, eps, "euler10").float()


@contextlib.contextmanager
def plain(m: Pi05Torch):
    """The original model: the expert's adapters off."""
    saved, m.lora = m.lora, {}
    try:
        yield m
    finally:
        m.lora = saved


@torch.no_grad()
def evaluate(br: Bridge, items: list, robot: int, samples: int, memo: dict, batch: int = 8) -> dict:
    gen = torch.Generator(device=br.m.device).manual_seed(4321)
    refs, arms, left = [], {"": [], "blind_": []}, []
    for i in range(0, len(items), batch):
        b = to_device(collate(items[i: i + batch]), br.m.device)
        eps = torch.randn(len(b["ids"]), samples, br.m.horizon, br.m.action_dim, device=br.m.device, generator=gen)
        if i not in memo:
            with plain(br.m) as t:
                h, pos, valid, pos0 = pack_prefix(t, b["new"], b["ids_new"])
                memo[i] = t.sample(t.prefix(h, pos, valid), valid, pos0, eps, "euler10")[:, :, :8, :robot].float().cpu()
        refs.append(memo[i])
        prep = br.prepare(b["old"], b["ids"])
        for name, args in (("", (b["new"], b["old"], b["s_new"], b["s_old"], b["s_pred"])),
                           ("blind_", (b["old"], b["old"], b["s_pred"], b["s_old"], b["s_pred"]))):
            kv, cond = br.correct(prep, *args)
            if not name:
                left.append(br.unexplained(kv, prep, br.prepare(b["new"], b["ids"])))
            arms[name].append(br.act(kv, prep, eps, cond)[:, :, :8, :robot].float().cpu())
    ref, out = torch.cat(refs), {}
    sd = ref.var(1).mean(dim=(0, 1)).sqrt()
    u = torch.stack(left).mean(0)  # share of the corrected layers' K/V change that is left over
    out |= {"kv_left": float(u.mean()), "kv_left_first": float(u[0].mean()), "kv_left_last": float(u[-1].mean())}
    for name, xs in arms.items():
        x = torch.cat(xs)
        e = energy_coefficient(x, ref)
        out |= {name + "e_coef": float(e.mean()), name + "e_coef_p95": float(e.quantile(0.95)),
                name + "spread": float((x.var(1).mean(dim=(0, 1)).sqrt() / sd).mean()),
                name + "shift_max": float(((x - ref).mean(dim=(0, 1, 2)) / sd).abs().max())}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--train", default="data/droid_train,data/droid_train2")
    p.add_argument("--teacher-cache", default="data/teacher_cache/s8,data/teacher_cache/s8_t2")
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--init-adapter", default="", help="expert LoRA to start from (a one-pass run's adapter.pt, e.g. a8_k1's)")
    p.add_argument("--init-bridge", default="", help="start from this run's bridge.pt: network, SigLIP copy and expert LoRA")
    p.add_argument("--aug", type=float, default=0.0, help="share of the frames whose newest images are changed")
    p.add_argument("--far", type=float, default=0.0, help="share of the frames whose earlier images are --far-lag steps back")
    p.add_argument("--far-lag", type=int, default=4)
    p.add_argument("--eval-news", type=int, default=0, help="dev frames per perturbation kind for the news_ evaluation")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--vit-layers", type=int, default=8)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--passes", type=int, default=1, choices=(1, 2), help="Euler passes of the expert")
    p.add_argument("--late", type=int, default=1, choices=(0, 1), help="read the expert's output this many steps late")
    p.add_argument("--kv-weight", type=float, default=0.0,
                   help="weight of the corrected K/V's error against the newest frame's true K/V (one more prefix per step)")
    p.add_argument("--predict", action="store_true", help="BridgeConfig.predict: the next state, predicted, in the prompt")
    p.add_argument("--kv-from", type=int, default=0, help="BridgeConfig.kv_from: correct only Gemma layers from this one on")
    p.add_argument("--no-state-token", action="store_true", help="BridgeConfig.state_token=False (128 rows, faster)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--energy-weight", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-4, help="the expert's LoRA")
    p.add_argument("--lr-net", type=float, default=3e-4)
    p.add_argument("--lr-fast", type=float, default=2e-5, help="the copy of SigLIP's first layers")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--steps", type=int, default=1000000)
    p.add_argument("--max-minutes", type=float, default=120)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-frames", type=int, default=128)
    p.add_argument("--eval-samples", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--auto-resume", action="store_true", help="continue from <out>/bridge.pt if it exists")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log, t0 = (out / "log.jsonl").open("a"), time.time()

    def emit(rec: dict) -> None:
        rec["time"] = time.strftime("%H:%M:%S")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    m = Pi05Torch(args.model, device="cuda", dtype=torch.bfloat16)
    robot = int(m.cfg.get("robot_action_dim", 8))
    pairs = Pairs([d for d in args.train.split(",") if d], args.model, args.predict, args.far, args.far_lag)
    cache = CacheSet([d for d in args.teacher_cache.split(",") if d], pairs.train, args.model)
    usable = pairs.usable(cache.usable_indices())
    dev = eval_pairs(args.dev, args.model, args.eval_frames, predict=args.predict)
    news = eval_pairs(args.dev, args.model, args.eval_frames, args.eval_news, perturb_old=False,
                      predict=args.predict)[len(dev):] if args.eval_news else []
    br = Bridge(m, BridgeConfig(vit_layers=args.vit_layers, width=args.width, depth=args.depth, layers=m.L,
                                expert_dim=m.width, state_token=not args.no_state_token, passes=args.passes,
                                late=args.late, predict=args.predict, kv_from=args.kv_from), seed=args.seed)
    lora = LoRA(m, lora_targets(m, ["expert"], 1), rank=args.rank, seed=args.seed)
    save_path, start, train_s0, saved_avg = out / "bridge.pt", 0, 0.0, None
    st = torch.load(save_path, map_location="cpu", weights_only=False) if args.auto_resume and save_path.exists() else None
    if args.init_bridge and args.init_adapter:
        raise SystemExit("--init-bridge already holds an expert adapter: not with --init-adapter")
    warm = torch.load(args.init_bridge, map_location="cpu", weights_only=False) if args.init_bridge and st is None else None
    init = (st or warm)["lora"] if st or warm else (
        torch.load(args.init_adapter, map_location="cpu", weights_only=False)["lora"] if args.init_adapter else None)
    if init is not None:
        if init["rank"] != lora.rank or set(init["ab"]) != set(lora.ab):
            raise SystemExit("the adapter to start from has other targets or another rank")
        with torch.no_grad():
            for n, (a, b) in lora.ab.items():
                a.copy_(init["ab"][n][0].to(a.device, a.dtype))
                b.copy_(init["ab"][n][1].to(b.device, b.dtype))
    lora.install(m)
    if st:
        br.load_state_dict(st["bridge"])
        start, train_s0, saved_avg = st["step"], st["train_s"], st["ema"]
        emit({"event": "resume", "step": start})
    elif warm:
        br.load_state_dict(warm["bridge"])
        with torch.no_grad():  # its averaged weights, the ones its evaluation scored
            for x, a in zip(lora.parameters() + list(br.net.parameters()) + list(br.fast.values()), warm["ema"]["avg"],
                            strict=True):
                x.copy_(a.to(x.device, x.dtype))
    else:  # the outputs' unit: how much K/V change between neighbouring training frames
        pick = torch.linspace(0, len(usable) - 1, 32).round().long().tolist()
        b = [to_device(collate([pairs[usable[i]]]), "cuda") for i in pick]
        br.calibrate([(br.prepare(x["old"], x["ids"]), br.prepare(x["new"], x["ids"])) for x in b])  # the same prompt rows
    groups = [{"params": lora.parameters(), "lr": args.lr}, {"params": list(br.net.parameters()), "lr": args.lr_net},
              {"params": list(br.fast.values()), "lr": args.lr_fast}]
    params = [x for g in groups for x in g["params"]]
    ema = WeightAverage(params, args.ema)
    if saved_avg is not None:
        ema.load_state_dict(saved_avg)
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
    emit({"event": "start", "train_frames": len(usable), "dev_frames": len(dev), "args": vars(args),
          "params": {k: sum(x.numel() for x in g["params"]) for k, g in zip(("lora", "net", "fast"), groups)},
          "kv_unit": [[round(float(y), 3) for y in x] for x in br.net.kv_unit], "load_s": round(time.time() - t0, 1)})
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(pairs, usable), batch_size=args.batch, shuffle=True,
                                         num_workers=args.workers, collate_fn=collate, drop_last=True,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    memo: dict = {}
    memo_news: dict = {}
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1 + start)

    def scores() -> dict:
        out = evaluate(br, dev, robot, args.eval_samples, memo)
        if news:
            out |= {"news_" + k: v for k, v in evaluate(br, news, robot, args.eval_samples, memo_news).items()
                    if k in ("e_coef", "e_coef_p95", "shift_max", "blind_e_coef", "kv_left")}
        return out

    def run_eval(step: int) -> None:
        if step > start:
            emit({"event": "eval_raw", "step": step, **scores()})
        with ema.applied():
            emit({"event": "eval", "step": step, **scores()})

    run_eval(start)
    t_run, step, seen, late = time.time(), start, 0, br.cfg.late

    def frac() -> float:
        return min(1.0, max(step / args.steps, (train_s0 + time.time() - t_run) / (60 * args.max_minutes)))

    def lr_factor(s: int) -> float:
        return min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * frac()))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    while frac() < 1.0:
        for b in loader:
            b = to_device(b, "cuda")
            pts, _, fin = cache.trajectory(b["n"])
            eps, y = pts[:, :, 0].to("cuda", non_blocking=True).float(), fin.to("cuda", non_blocking=True)
            if args.aug:
                b["new"], changed = augment(b["new"], args.aug, gen)
                c = changed.nonzero()[:, 0]
                if len(c):  # the cached targets belong to the unchanged images
                    y = y.clone()
                    y[c] = teach(m, b["new"][c], [b["ids_new"][i] for i in c.tolist()], eps[c]).to(y.dtype)
            prep = br.prepare(b["old"], b["ids"])
            kv, cond = br.correct(prep, b["new"], b["old"], b["s_new"], b["s_old"], b["s_pred"])
            pick = torch.randperm(cache.samples)[: args.samples]
            x = br.act(kv, prep, eps[:, pick], cond)
            loss_v = weighted_mse(x, y[:, pick][:, :, : y.shape[2] - late], robot)
            loss_e = energy_distance(x[:, :, :8, :robot].float(), y[:, :, :8, :robot].float(), pair=pick).mean()
            loss, loss_kv = loss_v + args.energy_weight * loss_e, None
            if args.kv_weight:
                loss_kv = br.unexplained(kv, prep, br.prepare(b["new"], b["ids"])).mean()
                loss = loss + args.kv_weight * loss_kv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ema.update()
            step, seen = step + 1, seen + len(b["ids"])
            if step % 50 == 0 or step <= 2:
                emit({"event": "train", "step": step, "loss_v": float(loss_v.detach()), "loss_e": float(loss_e.detach()),
                      **({} if loss_kv is None else {"loss_kv": float(loss_kv.detach())}),
                      "grad_norm": float(gn), "lr": sched.get_last_lr()[0], "frames_per_s": round(seen / (time.time() - t_run), 1)})
            if step % args.eval_every == 0 or frac() >= 1.0:
                run_eval(step)
                torch.save({"bridge": br.state_dict(), "lora": lora.state_dict(), "ema": ema.state_dict(), "step": step,
                            "train_s": train_s0 + time.time() - t_run, "args": vars(args)}, save_path.with_suffix(".tmp"))
                os.replace(save_path.with_suffix(".tmp"), save_path)
            if frac() >= 1.0:
                break
    emit({"event": "done", "steps": step, "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})


if __name__ == "__main__":
    main()
