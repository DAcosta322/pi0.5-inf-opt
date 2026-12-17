#!/usr/bin/env python
"""Which part of a layer-pruned student loses the accuracy (CPU, 2026-12-16)? Parts of a near-teacher with the same
image-token layout (a1_pool: pooled tokens, every layer, dev energy coefficient 0.033) are swapped into the student and
the student's SigLIP into the near-teacher. Scored like the trainer's dev evaluation: energy coefficient (R1 caps its
mean at 0.03), spread and largest mean shift against the original model's 10-step samples on clean dev frames.
The student's parts were trained together, so a swap also carries their mismatch: read large gaps only.
  CUDA_VISIBLE_DEVICES= python bench/student_swap.py --student checkpoints/s1 --frames 24
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--near", default=str(ROOT / "checkpoints/a1_pool"))
    p.add_argument("--student", default=str(ROOT / "checkpoints/s1"))
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--threads", type=int, default=40)
    p.add_argument("--out", default=str(ROOT / "results/student_swap.json"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    from pi05_train.data import collate, eval_frames
    from pi05_train.model import Pi05Torch, assemble, pack_prefix
    from pi05_train.train_distill import energy_coefficient, pool2_rows

    load = lambda d: Pi05Torch(d, device="cpu", dtype=torch.float32)  # noqa: E731
    t, a, s = load(args.teacher), load(args.near), load(args.student)
    keep = s.cfg["distilled"]["keep_text"]
    a_skip = (a.cfg.get("distilled") or {}).get("skip", 0)
    frames = eval_frames(ROOT / "data/droid101_dev.npz", args.teacher, args.frames)
    gen = torch.Generator().manual_seed(4321)
    got: dict[str, list] = {}
    t0 = time.time()
    for i in range(len(frames)):
        imgs, ids, _ = collate([frames[i]])
        eps = torch.randn(1, args.samples, t.horizon, t.action_dim, generator=gen)
        h, pos, valid, pos0 = pack_prefix(t, imgs, ids)
        got.setdefault("teacher", []).append(t.sample(t.prefix(h, pos, valid), valid, pos0, eps, "euler10"))
        tok = {n: pool2_rows(m.vision(imgs.flatten(0, 1)).view(1, 512, -1), 2) for n, m in (("a", a), ("s", s))}

        def run(vis: str, lm, skip: int, expert, layers=None):
            h, pos, valid, _, pos0 = assemble(lm, tok[vis][0], tok[vis][1], None, ids)
            kv = lm.prefix(h, pos, valid, skip=skip)
            return expert.sample(kv if layers is None else [kv[j] for j in layers], valid, pos0, eps, "euler10")

        for name, out in {
            "near-teacher": run("a", a, a_skip, a),
            "student": run("s", s, 0, s),
            "student SigLIP, near-teacher rest": run("s", a, a_skip, a),
            "near-teacher SigLIP, student rest": run("a", s, 0, s),
            "near-teacher SigLIP and prefix, student expert": run("a", a, a_skip, s, keep),
        }.items():
            got.setdefault(name, []).append(out)
        if i in (3, 11, len(frames) - 1):
            ref = torch.cat(got["teacher"])[:, :, :8, :8].float()
            sd = ref.var(1).mean(dim=(0, 1)).sqrt()
            table = {}
            for name, v in got.items():
                x = torch.cat(v)[:, :, :8, :8].float()
                c = energy_coefficient(x, ref) if name != "teacher" else torch.zeros(1)
                table[name] = {"e_coef": round(float(c.mean()), 4), "e_coef_p95": round(float(c.quantile(0.95)), 4),
                               "spread": round(float((x.var(1).mean(dim=(0, 1)).sqrt() / sd).mean()), 3),
                               "shift_max": round(float(((x.mean(1) - ref.mean(1)).mean(dim=(0, 1)) / sd).abs().max()), 3)}
            print(f"--- {i + 1} frames, {time.time() - t0:.0f} s", flush=True)
            for name, r in table.items():
                print(f"{name:50s} {r}", flush=True)
            pathlib.Path(args.out).write_text(json.dumps({"frames": i + 1, "samples": args.samples, "arms": table}, indent=1))


if __name__ == "__main__":
    main()
