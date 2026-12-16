#!/usr/bin/env python
"""R1 screen of trained add-ons with the training model (pi05_train/model.py) on the R1 frame set.

  python -m pi05_train.screen_r1 --arms "euler10;warp4s070@1.03;head=results/train/t1_k1/head.pt" \
      --out-dir results/r1_train
  bash <scratch>/score_r1.sh results/r1_train <dir>      # or dist_gate.py table on a dir with the engine's ref/null

Writes one candidate file per arm in scripts/r1_sample.py's format (robot [F, 64, 15, 8] robot-space actions, noise
seeds B, the same frames, episodes and kinds), so scripts/dist_gate.py scores it against the serving engine's
lossless ref and null arms. Arms:
  <schedule>[@<noise scale>]   a pi05_vllm/sampler.py schedule on the training model, e.g. euler10 (what the training
                               model itself costs against the engine's reference), warp4s070@1.03 (C4's sampler)
  head=<head.pt>               K expert passes on the head's grid, then the head (pi05_train/train_sampler.py)
  tokens=<compressor.pt>[+head=<head.pt>]
                               the compressed prefix (pi05_train/train_tokens.py), then euler10 or the head
Sampler arms' labels contain "schedule=" so the gate applies the step-reduction spread range, as for the engine's
schedule arms; compressor arms without a head get the strict range.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.data import DroidEvalFrames, collate  # noqa: E402
from pi05_train.model import Pi05Torch, pack_prefix  # noqa: E402

SEEDS_B = 200_000  # scripts/r1_sample.py SEEDS["B"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_test.npz"))
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--arms", required=True, help="';'-separated arms (see the module doc)")
    p.add_argument("--batch", type=int, default=8, help="frames per prefix batch")
    p.add_argument("--out-dir", default=str(ROOT / "results/r1_train"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    args = p.parse_args()

    from pi05_train.heads import SamplerHead, TokenCompressor
    from pi05_train.train_sampler import Grid, student
    from pi05_train.train_tokens import student_prefix
    from pi05_vllm.openpi_compat import load_norm_stats

    model = Pi05Torch(args.model, device=args.device, dtype=getattr(torch, args.dtype))
    robot_dim = int(model.cfg.get("robot_action_dim", 8))
    stats = load_norm_stats(pathlib.Path(args.model) / model.cfg.get("norm_stats_file", "norm_stats.json"))["actions"]
    frames = DroidEvalFrames(args.data, args.model, clean=args.clean, per_kind=args.per_kind)
    items = [frames[i] for i in range(len(frames))]
    episode = np.asarray([m["episode"] for *_, m in items])
    kind = np.asarray([m["kind"] for *_, m in items])
    frame = np.asarray([m["frame"] for *_, m in items])
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def load_head(path):
        ck = torch.load(path, map_location=model.device)
        head = SamplerHead(**ck["head_config"]).to(model.device).eval()
        head.load_state_dict(ck["head"])
        g = ck["grid"]
        grid = Grid(len(g["times"]), g["times"][1] if len(g["times"]) > 1 else 0.5, g["noise_scale"], False)
        return head, grid.to(model.device), len(g["times"])

    def full_prefix(imgs, ids):
        h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
        return model.prefix(h, pos, valid), valid, None, pos0

    for arm in [a for a in args.arms.split(";") if a]:
        prefix_fn, head_path, sched, scale = full_prefix, None, "euler10", 1.0
        if arm.startswith("tokens="):
            comp_path, _, head_path = arm[7:].partition("+head=")
            ck = torch.load(comp_path, map_location=model.device)
            comp = TokenCompressor(**ck["config"]).to(model.device).eval()
            comp.load_state_dict(ck["compressor"])
            label = f"tokens=comp+{pathlib.Path(comp_path).parent.name}"
            digest_src = pathlib.Path(comp_path).read_bytes()

            def prefix_fn(imgs, ids, comp=comp):
                return student_prefix(model, comp, imgs, ids)
        elif arm.startswith("head="):
            head_path = arm[5:]
            label, digest_src = "", b""
        else:
            sched, _, sc = arm.partition("@")
            scale = float(sc) if sc else 1.0
            label = f"schedule=torch-{sched}" + (f"+noise-{scale:g}" if scale != 1.0 else "")
            digest_src = arm.encode()
        if head_path:
            head, grid, k = load_head(head_path)
            label = (label + "+" if label else "") + f"schedule=head+k{k}+{pathlib.Path(head_path).parent.name}"
            digest_src += pathlib.Path(head_path).read_bytes()

            def sample_fn(kv, valid, bias, pos0, eps, head=head, grid=grid):
                return student(model, kv, valid, pos0, eps, grid, head, False, bias=bias)
        else:
            def sample_fn(kv, valid, bias, pos0, eps, sched=sched, scale=scale):
                return model.sample(kv, valid, pos0, eps, sched, noise_scale=scale, bias=bias)
        digest = hashlib.sha256(digest_src).hexdigest()[:12]

        path = out_dir / f"cand__{label}__{digest}.npz"
        if path.exists():
            print(f"{path.name} exists, skipped", flush=True)
            continue
        robot = np.empty((len(items), args.samples, model.horizon, robot_dim), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(items), args.batch):
                chunk = items[i: i + args.batch]
                imgs, ids, _ = collate(chunk)
                kv, valid, bias, pos0 = prefix_fn(imgs.to(model.device), ids)
                eps = torch.from_numpy(np.stack([
                    np.random.default_rng((SEEDS_B, i + j)).standard_normal(
                        (args.samples, model.horizon, model.action_dim), dtype=np.float32)
                    for j in range(len(chunk))])).to(model.device)
                x = sample_fn(kv, valid, bias, pos0, eps).float().cpu().numpy()
                robot[i: i + len(chunk)] = stats.unnormalize(x)[..., :robot_dim]
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, robot=robot, episode=episode, kind=kind, frame=frame, label=label, digest=digest, seeds="B",
                 samples=args.samples, data=args.data)
        tmp.replace(path)
        print(f"{path.name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
