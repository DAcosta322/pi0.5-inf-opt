#!/usr/bin/env python
"""Which pooled token layouts lose least (CPU, 2026-12-16)? The original weights, untrained, euler10, the same noises as
the full-token reference; scored with the trainer's dev metric (train_distill.energy_coefficient; R1 caps its mean at 0.03).

pool2 averages 2x2 patches of the whole 16x16 grid. The letterbox edges are at rows 3 and 13, so its cells mix padding
rows 2 and 13 into content rows 3 and 12. The layouts here pool content rows (3-12) and padding rows (0-2, 13-15)
apart: one block size HxW for the content and one for the padding, per camera (exterior/wrist when they differ), each
cell the mean of its patches at its top-left patch's RoPE position, cells in raster order per camera. A name ending in
"~" adds log(patches in the cell) to the cell's attention logits in the prefix and the expert (as if every patch of the
cell were still there with the cell's mean).
  CUDA_VISIBLE_DEVICES= python bench/layout_probe.py --frames 24 --samples 16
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
GRID, R0, R1, CAMS = 16, 3, 13, 2
# name -> "content[,padding]" blocks, or two of them separated by "/" (exterior / wrist); padding "-" drops it
LAYOUTS = {
    "pool2": "pool2",                   # 128 tokens, cells across the letterbox edges
    "c2x2,p1x4": "2x2,1x4",             # 128, aligned
    "c2x2,p3x4": "2x2,3x4",             # 96
    "c2x2,p-": "2x2,-",                 # 80
    "c2x2,p1x2": "2x2,1x2",             # 176
    "c1x2,p1x4": "1x2,1x4",             # 208
    "c2x1,p1x4": "2x1,1x4",             # 208
    "ext c1x1 / wrist c2x2": "1x1,3x8/2x2,3x8",  # 208
    "ext c2x2 / wrist c1x1": "2x2,3x8/1x1,3x8",  # 208
    "c1x1,p3x4": "1x1,3x4",             # 336: what the padding alone costs
    "c2x2,p1x1": "2x2,1x1",             # 272: what the content alone costs
}


def cells(spec: str) -> list[list[int]]:
    """Patches (camera * 256 + patch) of each token, ordered by camera and then top-left patch."""
    out = []
    per_cam = spec.split("/") if "/" in spec else [spec] * CAMS
    for cam, s in enumerate(per_cam):
        if s == "pool2":
            bands = [(0, GRID, 2, 2)]
        else:
            content, pad = s.split(",")
            h, w = map(int, content.split("x"))
            bands = [(R0, R1, h, w)]
            if pad != "-":
                h, w = map(int, pad.split("x"))
                bands += [(0, R0, h, w), (R1, GRID, h, w)]
        cam_cells = [[cam * 256 + (y + dy) * GRID + x + dx for dy in range(h) for dx in range(w)]
                     for a, b, h, w in bands for y in range(a, b, h) for x in range(0, GRID, w)]
        out += sorted(cam_cells, key=lambda c: c[0])
    return out


def pool(tok: torch.Tensor, cs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """tok [B, 512, D] -> ([B, len(cs), D] cell means, RoPE positions of the top-left patches)."""
    m = torch.zeros(len(cs), tok.shape[1])
    for i, c in enumerate(cs):
        m[i, c] = 1.0 / len(c)
    return torch.einsum("ij,bjd->bid", m, tok.float()).to(tok.dtype), torch.tensor([float(c[0]) for c in cs])


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--layouts", default="", help="';'-separated names of LAYOUTS (default: all)")
    p.add_argument("--out", default=str(ROOT / "results/layout_probe.json"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    from pi05_train.data import collate, eval_frames
    from pi05_train.model import Pi05Torch, assemble
    from pi05_train.train_distill import energy_coefficient, pool2_rows

    m = Pi05Torch(args.model, device="cpu", dtype=torch.float32)
    frames = eval_frames(ROOT / "data/droid101_dev.npz", args.model, args.frames)
    gen = torch.Generator().manual_seed(4321)
    items = []
    for i in range(len(frames)):
        imgs, ids, _ = collate([frames[i]])
        items.append((m.vision(imgs.flatten(0, 1)).view(1, CAMS * 256, -1), ids,
                      torch.randn(1, args.samples, m.horizon, m.action_dim, generator=gen)))
    a, b = pool(items[0][0], cells("pool2")), pool2_rows(items[0][0], CAMS)
    assert torch.allclose(a[0], b[0], atol=1e-4) and torch.equal(a[1], b[1]), "pool2 differs from the trainer's"

    def run(cs, weighted: bool = False) -> torch.Tensor:
        out = []
        for tok, ids, eps in items:
            rows, pos = (tok, torch.arange(CAMS * 256.0)) if cs is None else pool(tok, cs)
            ib = torch.tensor([float(len(c)) for c in cs]).log() if weighted else None
            h, q, valid, bias, pos0 = assemble(m, rows, pos, ib, ids)
            bias = bias if weighted else None
            out.append(m.sample(m.prefix(h, q, valid, bias=bias), valid, pos0, eps, "euler10", bias=bias)[:, :, :8, :8])
        return torch.cat(out).float()

    t0 = time.time()
    ref = run(None)
    sd = ref.var(1).mean(dim=(0, 1)).sqrt()
    print(f"reference: {time.time() - t0:.0f} s", flush=True)
    res = {}
    for name in [n for n in args.layouts.split(";") if n] or LAYOUTS:
        cs = cells(LAYOUTS[name.rstrip("~")])
        x = run(cs, name.endswith("~"))
        e = energy_coefficient(x, ref)
        res[name] = {"image_tokens": len(cs), "e_coef": round(float(e.mean()), 4), "e_median": round(float(e.median()), 4),
                     "e_p95": round(float(e.quantile(0.95)), 4),
                     "shift_max": round(float(((x - ref).mean(dim=(0, 1, 2)) / sd).abs().max()), 3),
                     "spread": round(float((x.var(1).mean(dim=(0, 1)).sqrt() / sd).mean()), 3)}
        print(f"{name:24s} {res[name]}  {time.time() - t0:.0f} s", flush=True)
        pathlib.Path(args.out).write_text(json.dumps({"frames": args.frames, "samples": args.samples, "arms": res}, indent=1))


if __name__ == "__main__":
    main()
