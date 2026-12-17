#!/usr/bin/env python
"""Latency of each candidate configuration, measured the same way in one job.

Per rung (a LossyConfig spec, see pi05_vllm/lossy.py): a fast lane with that configuration; graphs captured for the
prompt lengths of 32 DROID frames sent as the openpi client sends them; then
  wall      fast.infer over --iters calls after --warmup (fresh host-RNG noise, as deployed): p50/p90/p99;
  gpu/host  the same with CUDA events (host = wall - GPU);
  paced     with --pace-hz F: calls started F times a second, as a robot's control loop makes them, instead of back to
            back (an idle GPU may lower its clocks and its caches hold other data between calls);
  stages    per-stage GPU time (profile_stages), graph node counts and kernels per replay;
  drift     relative L2 of the actions against the lossless lane on 16 frames with the same noise (a sanity
            check, not the gate: R1 / R2 decide quality).
The lossless vLLM plugin path (L0) is re-measured first, in the same job. Rungs whose artifact (results/quant/) or fitted
schedule (results/sampler_fits.json, results/parallel_fits.json) does not exist yet are skipped.

  scripts/gpu_run.sh python bench/ladder.py [--fused-epilogues 1] [--rungs "C1:...;C2:..."] [--out results/ladder.json]
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench._phase0_common import ROOT, Results, guarded  # noqa: E402
from bench.latency_fast import kernel_table, pcts, rel_l2  # noqa: E402

# Safest first. The plan's C1-C4 all dropped the letterbox padding, which fails gate R1 on its own, and C2-C4 used 4-bit
# activations, which fail the CPU screen; these rungs keep every token and stay at 8 bits.
DEFAULT_RUNGS = ";".join([
    "L1:lossless",
    "S1:schedule=euler5",
    "S2:schedule=parz3,weights=q1a,kernels=best",
    "S3:schedule=parz2,weights=q1a,kernels=best",
    "S4:schedule=parz2,weights=q1a,kernels=best,depth=skip:1",
    "S3v:schedule=parz2,weights=q1a,kernels=vllm",
    "S5:schedule=euler5,weights=q1a,kernels=best",
    "S6:schedule=euler5,weights=q1a,kernels=best,depth=skip:1",
])


def available(cfg) -> str | None:
    """Why the rung cannot be built yet, or None."""
    from pi05_vllm.quant_apply import artifact_paths
    from pi05_vllm.sampler import get_schedule

    if cfg.weights != "bf16" and not artifact_paths(cfg.weights)[0].exists():
        return f"no artifact {cfg.weights}"
    from pi05_vllm.addons import artifact_path

    for lever in ("head", "compress"):
        name = getattr(cfg, lever)
        if name != "none" and not artifact_path(lever, name).exists():
            return f"no {lever} artifact {artifact_path(lever, name)}"
    try:
        get_schedule(cfg.schedule)
    except Exception as e:  # noqa: BLE001
        return f"schedule {cfg.schedule}: {e}"
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--rungs", default=DEFAULT_RUNGS, help="';'-separated name:LossyConfig specs")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--baseline-iters", type=int, default=200)
    p.add_argument("--pace-hz", type=float, default=0.0, help="also time --pace-iters calls at this rate (0: off; 15)")
    p.add_argument("--pace-iters", type=int, default=300)
    p.add_argument("--fused-epilogues", default=None, choices=("0", "1"),
                   help="PI05_FUSED_EPILOGUES for the whole engine (default: the environment's)")
    p.add_argument("--out", default=str(ROOT / "results/ladder.json"))
    args = p.parse_args()
    if args.fused_epilogues is not None:
        os.environ["PI05_FUSED_EPILOGUES"] = args.fused_epilogues
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath, graph_node_counts
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.samples import client_side, droid_frames, gate_noise

    res = Results(args.out)
    rungs = [(r.split(":", 1)[0], LossyConfig.parse(r.split(":", 1)[1])) for r in args.rungs.split(";") if r]
    t0 = time.time()
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    res.put(["setup"], {"engine_load_s": round(time.time() - t0, 1), "device": torch.cuda.get_device_name(),
                        "fused_epilogues": os.environ.get("PI05_FUSED_EPILOGUES", "0"), "iters": args.iters})
    frames = droid_frames()
    sent = [client_side(frames[i % len(frames)]) for i in range(32)]
    lossless = Pi05FastPath.from_llm(llm)
    prepped = [FastDroidPolicy(lossless, codec).prepare(o) for o in sent]
    lengths = sorted({len(ids) for _, ids in prepped})
    ref_actions = [lossless.infer(*prepped[i], noise=gate_noise(i, 3)) for i in range(16)]

    # L0 first, while the bf16 weights are active (the rungs swap low-bit weights in place)
    def baseline():
        for i in range(10):
            llm.encode({"data": {**sent[i % len(sent)], "seed": i}}, pooling_task="plugin", use_tqdm=False)
        wall = []
        for i in range(args.baseline_iters):
            t = time.perf_counter()
            llm.encode({"data": {**sent[i % len(sent)], "seed": i}}, pooling_task="plugin", use_tqdm=False)
            wall.append((time.perf_counter() - t) * 1e3)
        return {"wall_ms": pcts(wall)}

    if args.baseline_iters:
        guarded(res, ["L0_vllm_plugin"], baseline)

    for name, cfg in rungs:
        why = available(cfg)
        res.put(["rungs", name, "config"], {"spec": cfg.label(), "digest": None if why else cfg.digest()})
        if why:
            res.put(["rungs", name, "skipped"], why)
            print(f"{name}: skipped ({why})", flush=True)
            continue

        def build(cfg=cfg):
            lane = lossless if cfg.lossless else Pi05FastPath.from_llm(llm, lossy=cfg)
            lane.capture(lengths)
            return lane

        try:
            t1 = time.time()
            lane = build()
            res.put(["rungs", name, "capture_s"], round(time.time() - t1, 1))
        except Exception as e:  # noqa: BLE001
            res.put(["rungs", name, "error"], f"{type(e).__name__}: {e}")
            print(f"{name}: build failed: {e}", flush=True)
            continue

        def latency(lane=lane):
            for i in range(args.warmup):
                lane.infer(*prepped[i % len(prepped)])
            wall = []
            for i in range(args.iters):
                imgs, ids = prepped[i % len(prepped)]
                t = time.perf_counter()
                lane.infer(imgs, ids)
                wall.append((time.perf_counter() - t) * 1e3)
            lane.time_gpu = True
            twall, gpu = [], []
            for i in range(args.iters):
                imgs, ids = prepped[i % len(prepped)]
                t = time.perf_counter()
                lane.infer(imgs, ids)
                twall.append((time.perf_counter() - t) * 1e3)
                gpu.append(lane.last_gpu_ms)
            lane.time_gpu = False
            return {"wall_ms": pcts(wall), "timed_wall_ms": pcts(twall), "gpu_ms": pcts(gpu),
                    "host_ms": pcts(np.asarray(twall) - np.asarray(gpu)), "fallback_calls": lane.fallback_calls}

        guarded(res, ["rungs", name, "latency"], latency)

        def paced(lane=lane):
            period, wall, late = 1.0 / args.pace_hz, [], 0
            due = time.perf_counter() + period
            for i in range(args.pace_iters):
                imgs, ids = prepped[i % len(prepped)]
                late += time.perf_counter() > due
                while (left := due - time.perf_counter()) > 0:
                    time.sleep(left)
                t = time.perf_counter()
                lane.infer(imgs, ids)
                wall.append((time.perf_counter() - t) * 1e3)
                due += period
            return {"hz": args.pace_hz, "wall_ms": pcts(wall), "late_starts": int(late)}

        if args.pace_hz > 0:
            guarded(res, ["rungs", name, "paced"], paced)
            print(f"{name}: paced {res.data['rungs'][name].get('paced')}", flush=True)
        t_main = len(prepped[0][1])
        guarded(res, ["rungs", name, "stages_ms"],
                lambda lane=lane: {k: round(v, 4) for k, v in lane.profile_stages(t_main).items()})
        guarded(res, ["rungs", name, "graph_nodes"], lambda lane=lane: graph_node_counts(lane.graphs[lane.bucket(t_main)]))
        lane.infer(*prepped[0])
        guarded(res, ["rungs", name, "kernels"],
                lambda lane=lane: kernel_table(lane.graphs[lane.bucket(t_main)].replay, 5))
        guarded(res, ["rungs", name, "drift_vs_lossless"], lambda lane=lane: {
            "rel_l2": pcts([rel_l2(lane.infer(*prepped[i], noise=gate_noise(i, 3)), ref_actions[i])
                            for i in range(16)])})
        lat = res.data["rungs"][name].get("latency") or {}
        print(f"{name}: wall {lat.get('wall_ms')} stages {res.data['rungs'][name].get('stages_ms')}", flush=True)

    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
