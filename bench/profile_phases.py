#!/usr/bin/env python
"""Per-phase latency breakdown of one pi0.5 inference inside vLLM.

CUDA events around embed_multimodal (SigLIP + projector), the prefix forward and the pooler (denoise),
plus host-side wall time of the whole LLM.encode call. Optionally a torch.profiler kernel table.

  scripts/gpu_run.sh python bench/profile_phases.py [--eager] [--torch-profile]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def install_timers(model) -> bool:
    import torch

    model._pi05_events = []  # list of (name, start, end)

    def wrap(obj, attr, name):
        inner = getattr(obj, attr)

        def timed(*a, **kw):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = inner(*a, **kw)
            e.record()
            model._pi05_events.append((name, s, e))
            return out

        setattr(obj, attr, timed)

    model._pi05_wrap = wrap
    wrap(model, "forward", "prefix")
    wrap(model.pooler, "forward", "denoise")
    return True


def install_vision_timer(worker) -> str:
    """Time the encoder runner (covers both the encoder-CUDA-graph and the eager path)."""
    model = worker.model_runner.get_model()
    enc = getattr(getattr(worker.model_runner, "model_state", None), "encoder_runner", None)
    if enc is not None:
        model._pi05_wrap(enc, "execute_mm_encoder", "vision")
        return "encoder_runner" + ("+cudagraph" if enc.has_cudagraph() else "")
    model._pi05_wrap(model, "embed_multimodal", "vision")
    return "embed_multimodal"


def collect(model) -> list[tuple[str, float]]:
    import torch

    torch.cuda.synchronize()
    out = [(n, s.elapsed_time(e)) for n, s, e in model._pi05_events]
    model._pi05_events.clear()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--eager", action="store_true")
    p.add_argument("--no-encoder-graph", action="store_true")
    p.add_argument("--quantization", default=None, help="e.g. fp8_per_channel (opt-in FP8 tier, prefix linears)")
    p.add_argument("--server-resize", action="store_true", help="send raw-size images (server resizes)")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--torch-profile", action="store_true")
    p.add_argument("--capture-sizes", default="528:784:16")
    p.add_argument("--extra-compilation", default=None, help="JSON merged into compilation_config")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    a, b, c = (int(x) for x in args.capture_sizes.split(":"))
    extra = json.loads(args.extra_compilation) if args.extra_compilation else None
    from pi05_vllm.engine import make_llm

    llm = make_llm(
        args.model,
        eager=args.eager,
        capture_sizes=list(range(a, b, c)),
        encoder_graph=not args.no_encoder_graph,
        **({"quantization": args.quantization} if args.quantization else {}),
        extra_compilation=extra,
    )

    from pi05_vllm.samples import client_side, droid_observation

    obs = [droid_observation(i) for i in range(8)]
    if not args.server_resize:
        obs = [client_side(o) for o in obs]  # as openpi's DROID client sends them (224x224)

    def infer(i):
        return llm.encode({"data": {**obs[i % len(obs)], "seed": i}}, pooling_task="plugin", use_tqdm=False)

    for i in range(args.warmup):
        infer(i)
    llm.apply_model(install_timers)
    vision_hook = llm.collective_rpc(install_vision_timer)[0]
    phases: dict[str, list[float]] = {}
    wall = []
    for i in range(args.iters):
        t = time.perf_counter()
        infer(i)
        wall.append((time.perf_counter() - t) * 1e3)
        for name, ms in llm.apply_model(collect)[0]:
            if name == "prefix" and ms < 1e-3:
                continue
            phases.setdefault(name, []).append(ms)

    def stats(v):
        v = sorted(v)
        return {"p50": round(statistics.median(v), 3), "p90": round(v[int(0.9 * (len(v) - 1))], 3), "min": round(v[0], 3)}

    report = {
        "eager": args.eager,
        "encoder_graph": not args.no_encoder_graph,
        "server_resize": args.server_resize,
        "extra_compilation": extra,
        "env": {k: v for k, v in os.environ.items() if k.startswith("PI05_")},
        "vision_hook": vision_hook,
        "wall_ms": stats(wall),
        "phases_ms": {k: stats(v) for k, v in phases.items()},
    }
    gpu = sum(report["phases_ms"][k]["p50"] for k in report["phases_ms"])
    report["gpu_phases_sum_p50"] = round(gpu, 3)
    report["host_overhead_p50"] = round(report["wall_ms"]["p50"] - gpu, 3)
    print(json.dumps(report, indent=1))

    if args.torch_profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for i in range(5):
                infer(i)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=45))
        trace = pathlib.Path(os.environ.get("PI05_TRACE", "/tmp/pi05_trace.json"))
        prof.export_chrome_trace(str(trace))
        print("trace:", trace)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
