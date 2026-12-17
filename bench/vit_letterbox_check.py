#!/usr/bin/env python
"""Letterbox on the Triton SigLIP path (2026-12-16): image tokens and vision-stage time against vLLM's SigLIP modules.

The --spec lane (patches=letterbox) encodes DROID frames twice: Pi05FastPath._vit_triton(content_rows=True) (the
Triton GEMMs; attention on FA2, since 160 patches per image is not a power of two) and _encode_rows (vLLM's modules,
the letterbox path before 2026-12-16). Prints and writes the image tokens' rel L2 per frame and the vision stage's
graph time both ways. bench/tune_vit.py --check-lane runs the same comparison on the full grid (rel L2 max 0.0041
lossless, 0.0076 with q1v, job 1384).
  PI05_VIT_TRITON=1 PI05_TUNED_VIT=results/tuned_vit3.json python bench/vit_letterbox_check.py
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stage_ms(lane, tb: int, reps: int = 50) -> float:
    import torch

    with torch.inference_mode():
        hs = torch.empty(lane.n_img + tb, lane.prefix.config.hidden_size, dtype=torch.bfloat16, device=lane.device)
        g = lane._capture(lambda: hs.copy_(lane._embed(tb)))
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    b.synchronize()
    del g
    return round(a.elapsed_time(b) / reps, 4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--spec", default="schedule=euler1,patches=letterbox,weights=q1v,kernels=best,depth=skip:1")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "results/vit_letterbox_check.json"))
    args = p.parse_args()
    if os.environ.get("PI05_VIT_TRITON") != "1":
        raise SystemExit("set PI05_VIT_TRITON=1 (bench/kernel_flags.sh)")

    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.samples import client_side, droid_frames

    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    cfg = LossyConfig.parse(args.spec)
    if cfg.patches != "letterbox":
        raise SystemExit("--spec must set patches=letterbox")
    lane = Pi05FastPath.from_llm(llm, lossy=cfg)
    policy = FastDroidPolicy(lane, codec)
    errs, times = [], {}
    for i, fr in enumerate(droid_frames()[: args.frames]):
        imgs, ids = policy.prepare(client_side(fr))
        lane.capture(len(ids))
        lane.infer(imgs, ids)  # stages the frame
        toks = {}
        for mode in (False, True):
            lane.vit_triton = mode
            lane._ensure_weights()
            with torch.inference_mode(), lane._kernels():
                lane.d_in.copy_(lane.h_in)
                t = lane._vit_triton(lane.pixels, content_rows=True) if mode else lane._encode_rows(lane.pixels)
                if t is None:
                    raise SystemExit("the Triton SigLIP path declined this lane (fake-quant hooks?)")
                toks[mode] = t.float()
            if i == 0:
                times["triton" if mode else "vllm"] = stage_ms(lane, lane.bucket(len(ids)))
        assert toks[True].shape == toks[False].shape, (toks[True].shape, toks[False].shape)
        errs.append(float((toks[True] - toks[False]).norm() / toks[False].norm()))
    lane.vit_triton = True
    out = {"spec": cfg.label(), "image_token_shape": list(toks[True].shape), "image_tokens_rel_l2": errs,
           "rel_l2_max": max(errs), "vision_stage_ms": times}
    print(f"letterbox: image tokens {list(toks[True].shape)}, rel L2 max {max(errs):.4g}, vision stage {times}",
          flush=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
