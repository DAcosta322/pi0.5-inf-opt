#!/usr/bin/env python
"""Actions of two or more fast-lane configurations on the same frames and noises: relative L2 of each against the first,
next to the first one's own seed-to-seed spread. For checking real kernels (kernels=best) against the simulated ones R1
screens reason about (kernels=fake).
  python bench/lane_compare.py --specs "weights=q1p,kernels=fake;weights=q1p,kernels=best;weights=q1v,kernels=best"
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--specs", required=True, help="';'-separated LossyConfig specs; the first is the reference")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--out", default="")
    args = p.parse_args()
    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.samples import client_side, droid_frames

    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    frames = [client_side(f) for f in droid_frames()[: args.frames]]
    ref, out = None, {}
    for spec in args.specs.split(";"):
        lane = Pi05FastPath.from_llm(llm, lossy=LossyConfig.parse(spec))
        policy = FastDroidPolicy(lane, codec)
        acts = torch.stack([torch.stack([torch.as_tensor(lane.infer(*policy.prepare(f), seed=s)).float().cpu()[..., :8]
                                         for s in range(args.seeds)]) for f in frames])  # [F, S, H, 8]
        if ref is None:
            ref = acts
            spread = float((ref - ref.mean(1, keepdim=True)).norm())
        d = float((acts - ref).norm())
        out[spec] = {"rel_l2": round(d / float(ref.norm()), 5), "error_over_spread": round(d / max(spread, 1e-9), 4)}
        print(spec, out[spec], flush=True)
        del lane, policy
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({"frames": len(frames), "seeds": args.seeds, "specs": out}, indent=1))


if __name__ == "__main__":
    main()
