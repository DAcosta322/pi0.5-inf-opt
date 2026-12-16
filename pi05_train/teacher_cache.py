#!/usr/bin/env python
"""Teacher targets for distillation, computed once per training frame (pi0.5 frozen): openpi's 10-step Euler
sampler on the full prefix (the R1 reference) from S fixed noises per frame of data/droid_train.

  scripts/gpu_submit.sh --time 01:30:00 --name tcache python -m pi05_train.teacher_cache --out data/teacher_cache/s8

Stored: v.npy [N, S, 10, H, A] float16, the teacher's velocity at each of its 10 points (bf16 model outputs, which
float16 holds exactly in their range), and meta.json (model, frames, a hash of the frames' sources, seed, the
schedule, progress). Not stored, because they follow exactly: the noises, eps(n) = randn((S, H, A)) from a CPU
torch.Generator seeded with seed * 1_000_003 + n; the points x_0 = eps, x_{k+1} = x_k + step_k v_k (the sampler's own
fp32 update, in the same order); the final sample x_10. A killed build resumes from meta.json's rows_done.

TeacherCache(dir, frames) serves batches by frame index (the "n" of DroidTrainFrames' meta): eps, velocities,
points, final, all float32 on the CPU. pi05_train.train_sampler and pi05_train.train_tokens take
--teacher-cache DIR and then skip the teacher's prefix and sampling passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEDULE = "euler10"


def noise(seed: int, n: int, samples: int, horizon: int, action_dim: int) -> torch.Tensor:
    """The cached noises of frame n: [S, H, A] float32 (CPU generator: the same values on every machine)."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + int(n))
    return torch.randn((samples, horizon, action_dim), generator=g)


def sources_digest(frames) -> str:
    h = hashlib.sha256()
    for k, part in enumerate(frames.parts):
        for s in part["source"]:
            h.update(str(s).encode())
            h.update(b"\n")
    return h.hexdigest()[:16]


def model_digest(model_dir: str | pathlib.Path) -> str:
    """config.json and the safetensors files' names and sizes (cheap; catches another checkpoint)."""
    d = pathlib.Path(model_dir)
    h = hashlib.sha256((d / "config.json").read_bytes())
    for f in sorted(d.glob("*.safetensors")):
        h.update(f"{f.name}:{f.stat().st_size}".encode())
    return h.hexdigest()[:16]


def _write_meta(path: pathlib.Path, meta: dict) -> None:
    tmp = path / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, path / "meta.json")


class TeacherCache:
    def __init__(self, path: str | pathlib.Path, frames=None, model_dir: str | pathlib.Path | None = None):
        self.path = pathlib.Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        if not self.meta.get("complete"):
            raise ValueError(f"{self.path}: incomplete teacher cache ({self.meta.get('rows_done')} of "
                             f"{self.meta.get('frames')} frames)")
        self.frames = int(self.meta["frames"])
        self.samples = int(self.meta["samples"])
        self.horizon, self.action_dim = int(self.meta["horizon"]), int(self.meta["action_dim"])
        self.seed = int(self.meta["seed"])
        self.steps = [float(s) for s in self.meta["steps"]]
        self.times = [float(t) for t in self.meta["times"]]
        self.v = np.load(self.path / "v.npy", mmap_mode="r")
        if self.v.shape != (self.frames, self.samples, len(self.times), self.horizon, self.action_dim):
            raise ValueError(f"{self.path}: v.npy shape {self.v.shape} does not match meta.json")
        if frames is not None:
            if len(frames) < self.frames or sources_digest(frames) != self.meta["sources_digest"]:
                raise ValueError(f"{self.path}: built from other training frames than {frames.parts and 'these'}")
        if model_dir is not None and model_digest(model_dir) != self.meta["model_digest"]:
            raise ValueError(f"{self.path}: built with another checkpoint than {model_dir}")

    def eps(self, ns) -> torch.Tensor:
        return torch.stack([noise(self.seed, n, self.samples, self.horizon, self.action_dim) for n in ns])

    def velocities(self, ns) -> torch.Tensor:
        idx = np.asarray([int(n) for n in ns])
        return torch.from_numpy(np.asarray(self.v[idx], dtype=np.float32))  # [B, S, K, H, A]

    def trajectory(self, ns) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(points [B, S, K, H, A]: where each velocity was evaluated, velocities, final sample [B, S, H, A])."""
        v = self.velocities(ns)
        x = self.eps(ns)
        pts = []
        for k, step in enumerate(self.steps):
            pts.append(x)
            x = x + step * v[:, :, k]
        return torch.stack(pts, 2), v, x

    def final(self, ns) -> torch.Tensor:
        return self.trajectory(ns)[2]


@torch.no_grad()
def build(args) -> None:
    from pi05_train.data import collate, train_frames
    from pi05_train.model import Pi05Torch, pack_prefix
    from pi05_vllm.sampler import get_schedule

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = train_frames(args.train, args.model)  # DROID or LIBERO shards
    n_all = len(frames) if args.limit is None else min(args.limit, len(frames))
    model = Pi05Torch(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    sch = get_schedule(SCHEDULE)
    times, steps = [float(t) for t in sch.times], [float(s) for s in sch.steps]
    if any(float(b) != 0.0 for b in sch.betas):
        raise SystemExit(f"{SCHEDULE} is expected to be plain Euler")
    shape = (n_all, args.samples, len(times), model.horizon, model.action_dim)
    meta = {"model": str(args.model), "model_digest": model_digest(args.model), "train": str(args.train),
            "frames": n_all, "frames_available": len(frames), "sources_digest": sources_digest(frames),
            "samples": args.samples, "seed": args.seed, "horizon": model.horizon, "action_dim": model.action_dim,
            "schedule": SCHEDULE, "times": times, "steps": steps, "dtype": args.dtype, "storage": "float16",
            "rows_done": 0, "complete": False}
    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else None
    same = old is not None and all(old.get(k) == meta[k] for k in
                                   ("model_digest", "frames", "sources_digest", "samples", "seed", "times", "steps"))
    if same and (out / "v.npy").exists():
        v = np.lib.format.open_memmap(out / "v.npy", mode="r+")
        meta["rows_done"] = int(old["rows_done"])
        meta["complete"] = bool(old.get("complete"))
    else:
        v = np.lib.format.open_memmap(out / "v.npy", mode="w+", dtype=np.float16, shape=shape)
    if meta["complete"]:
        print(f"{out}: already complete ({n_all} frames)")
        return
    start = meta["rows_done"]
    print(f"teacher cache: frames {start}..{n_all} of {len(frames)}, {args.samples} noises each, -> {out}", flush=True)
    sub = torch.utils.data.Subset(frames, range(start, n_all))
    loader = torch.utils.data.DataLoader(sub, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                         collate_fn=collate, prefetch_factor=4 if args.workers > 0 else None)
    t0, done, last_save = time.time(), start, time.time()
    for imgs, ids, metas in loader:
        ns = [m["n"] for m in metas]
        if ns != list(range(done, done + len(ns))):
            raise RuntimeError(f"frames out of order: expected {done}.., got {ns[:3]}..")
        h, pos, valid, pos0 = pack_prefix(model, imgs.to(model.device, non_blocking=True), ids)
        kv = model.prefix(h, pos, valid)
        x = torch.stack([noise(args.seed, n, args.samples, model.horizon, model.action_dim) for n in ns])
        x = x.to(model.device)
        b, s = x.shape[:2]
        vs = []
        for t, step in zip(times, steps):
            vel = model.velocity(kv, valid, pos0, x, torch.full((b, s), t, device=x.device))
            vs.append(vel)
            x = x + step * vel
        v[done : done + b] = torch.stack(vs, 2).to(torch.float16).cpu().numpy()
        done += b
        if time.time() - last_save > 60 or done == n_all:
            v.flush()
            meta["rows_done"] = done
            _write_meta(out, meta)
            last_save = time.time()
            rate = (done - start) / (time.time() - t0)
            print(f"{done}/{n_all} frames, {rate:.1f} frames/s, eta {(n_all - done) / max(rate, 1e-9) / 60:.1f} min",
                  flush=True)
    v.flush()
    meta["rows_done"] = done
    meta["complete"] = done == n_all
    meta["build_minutes"] = round((time.time() - t0) / 60, 1)
    _write_meta(out, meta)
    print(f"done: {done} frames in {meta['build_minutes']} min; {v.nbytes / 2**30:.2f} GiB", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--train", default=str(ROOT / "data/droid_train"))
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="first N frames only (tests)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    build(p.parse_args())


if __name__ == "__main__":
    main()
