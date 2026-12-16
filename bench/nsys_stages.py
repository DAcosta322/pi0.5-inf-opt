#!/usr/bin/env python
"""Kernel-level timeline of the fast lane's stages, for Nsight Systems.

For each configuration (a LossyConfig spec): the fast lane is built and called once on a DROID frame, then the three
stage graphs that profile_stages() times (vision+embed, prefix, denoise) and the whole graph are each replayed --iters
times inside an NVTX range "<name>|<stage>|<iters>", with a synchronize before the range closes, so every kernel of a
range runs inside its time window. CUDA-event timings of the same graphs are stored alongside (--out), to check how
much the tracer slows them down.

  nsys profile -t cuda,nvtx --cuda-graph-trace=node -o results/nsys/lane --force-overwrite true \\
      python bench/nsys_stages.py --specs "L1:lossless;S6:schedule=euler5,weights=q1a,kernels=best,depth=skip:1"
  python bench/nsys_summary.py results/nsys/lane.nsys-rep      # CPU: per-stage, per-kernel tables
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench._phase0_common import ROOT, Results, guarded  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--specs", required=True, help="';'-separated name:LossyConfig specs")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--event-iters", type=int, default=200)
    p.add_argument("--out", default=str(ROOT / "results/nsys_stages.json"))
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.samples import client_side, droid_frames

    res = Results(args.out)
    t0 = time.time()
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    res.put(["setup"], {"engine_load_s": round(time.time() - t0, 1), "device": torch.cuda.get_device_name(),
                        "iters": args.iters})
    obs = client_side(droid_frames()[0])
    lossless = Pi05FastPath.from_llm(llm)
    imgs, ids = FastDroidPolicy(lossless, codec).prepare(obs)

    for item in [s for s in args.specs.split(";") if s]:
        name, spec = item.split(":", 1)
        cfg = LossyConfig.parse(spec)
        res.put([name, "spec"], cfg.label())

        def run(cfg=cfg, name=name):
            lane = lossless if cfg.lossless else Pi05FastPath.from_llm(llm, lossy=cfg)
            lane.capture(len(ids))
            lane.infer(imgs, ids)  # staging contents for the stage graphs
            graphs, steps = stage_graphs(lane, len(ids))
            timed = {}
            for stage, g in graphs.items():
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(args.event_iters):
                    g.replay()
                b.record()
                torch.cuda.synchronize()
                timed[stage] = round(a.elapsed_time(b) / args.event_iters, 4)
            for stage, g in graphs.items():
                torch.cuda.nvtx.range_push(f"{name}|{stage}|{args.iters}")
                for _ in range(args.iters):
                    g.replay()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            print(f"{name}: {timed} (denoise steps {steps})", flush=True)
            return {"event_ms": timed, "denoise_steps": steps}

        guarded(res, [name, "result"], run)


def stage_graphs(lane, num_text_tokens: int):
    """The graphs profile_stages() times, kept: vision_embed, prefix, denoise, total."""
    import torch

    lane._ensure_weights()
    with torch.inference_mode(), lane.expert.using_schedule(lane.schedule):
        tb = lane.bucket(num_text_tokens)
        if lane._h_static is None:
            lane._h_static = torch.zeros(lane.max_tokens, lane.prefix.config.hidden_size, dtype=torch.bfloat16,
                                         device=lane.device)
        hs = lane._h_static[: lane.n_img + tb]
        graphs = {
            "vision_embed": lane._capture(lambda: hs.copy_(lane._embed(tb))),
            "prefix": lane._capture(lambda: lane._prefix_layers(hs.clone(), tb)),
            "denoise": lane._capture(lane._denoise),
            "total": lane.graphs[tb],
        }
        steps = getattr(lane.expert, "num_steps", None)
    return graphs, steps


if __name__ == "__main__":
    main()
