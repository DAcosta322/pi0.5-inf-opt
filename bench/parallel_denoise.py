#!/usr/bin/env python
"""Parallel-in-time expert passes on the GPU, in the real model: are they right, and what do they cost?

  scripts/gpu_submit.sh --time 01:00:00 --name pardenoise python bench/parallel_denoise.py [--out results/parallel_denoise.json]

1. exact    Pi05ActionExpert.nodes_pass on 10 timesteps against step() one timestep at a time, on real prefix K/V
2. cost     GPU ms per pass in a CUDA graph for 1-10 timesteps (15 rows each), next to step()
3. sweep    GEMM tiles (ops/skinny_gemm.ROWS_SWEEP) and attention tiles, changed one at a time inside the real pass, at 5,
            8 and 10 timesteps; the winners are used from here on and printed for TUNED_ROWS / DEFAULT_NODES_ATTN_CONFIG
4. lanes    the fast lane with --schedules: output distance to the 10 Euler steps under the same noise on DROID dev
            frames, GPU ms per stage and wall time. picard10 must reproduce euler10; the others are lossy.
Schedules come from pi05_vllm/sampler.py (par<P>, parz<P>: bench/sampler_study.py --export). A quality verdict needs
scripts/dist_gate.py; the distances here are a plumbing check.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench._phase0_common import ROOT, Results, graph_time_us, guarded, rel_err  # noqa: E402
from bench.lossy_smoke import dist, pcts  # noqa: E402

# Attention tiles that fit in 99 KB of shared memory (bench/aot_check.py nodes_sweep): 64 or more query rows per CTA
# need 100 KB or more, and one of them ended job 1347's sweep.
ATTN_SWEEP = ((32, 32, 4, 4, 3), (32, 32, 2, 4, 3), (32, 32, 8, 4, 3), (32, 32, 4, 4, 2), (32, 32, 4, 8, 3),
              (32, 64, 4, 4, 2), (16, 32, 4, 4, 3), (16, 32, 8, 4, 3), (16, 32, 2, 4, 3), (16, 64, 4, 4, 2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--schedules", default="euler5,euler3,euler2,picard3,picard10,par2,par3,parz1,parz2,parz3")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--out", default=str(ROOT / "results/parallel_denoise.json"))
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    res = Results(args.out)
    res.put(["args"], vars(args))
    guarded(res, ["status"], lambda: run(res, args) or "ok")
    print("wrote", args.out)


def run(res: Results, args) -> None:
    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath, graph_node_counts
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops.expert_attn import NodesAttention, NodesAttnConfig
    from pi05_vllm.sampler import PARALLEL_GRID, get_schedule, picard
    from pi05_vllm.samples import client_side, droid_frames, gate_noise

    torch.set_grad_enabled(False)
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    ref = Pi05FastPath.from_llm(llm)
    policy = FastDroidPolicy(ref, codec)
    expert, hz = ref.expert, ref.horizon
    frames = droid_frames(args.data)[: args.frames]
    prepped = [policy.prepare(client_side(f)) for f in frames]
    lengths = sorted({len(ids) for _, ids in prepped})
    ref.capture(lengths)
    ref_out = [ref.infer(im, ids, noise=gate_noise(i, 0)) for i, (im, ids) in enumerate(prepped)]
    other = [ref.infer(im, ids, noise=gate_noise(i, 1)) for i, (im, ids) in enumerate(prepped)]
    res.put(["noise_to_noise_rel_l2"], pcts([dist(b, a) for a, b in zip(ref_out, other)]))

    # ------------------------------------------------------------ the pass itself, on the last frame's prefix K/V
    expert.set_schedule(picard(2))  # same 10 timesteps as euler10; also allocates the multi-node buffers
    table = expert.ada_table
    expert.attn.set_prefix_len(ref.slot_len)
    positions = torch.arange(hz, device=ref.device) + ref.pos_len
    x0 = torch.from_numpy(gate_noise(0, 0)).to(ref.device)
    times = torch.tensor(get_schedule("euler10").times, device=ref.device)
    xs = times[:, None, None] * x0 + (1 - times[:, None, None]) * torch.from_numpy(ref_out[0]).to(ref.device)

    def exact():
        one = torch.stack([expert.step(xs[n], n, positions, ref.slot_len).float() for n in range(PARALLEL_GRID)])
        out = {}
        for r in (1, 5, 8, 9, 10):
            many = expert.nodes_pass(xs[:r], table[:r], positions).float()
            out[f"nodes={r}"] = {"rel_l2": rel_err(many, one[:r]),
                                 "worst_node": max(rel_err(many[n], one[n]) for n in range(r))}
        # a node must not see another node's suffix: changing node 0 leaves the others bit-identical
        a = expert.nodes_pass(xs[:8], table[:8], positions).clone()
        ys = xs[:8].clone()
        ys[0] = -ys[0]
        b = expert.nodes_pass(ys, table[:8], positions)
        out["nodes_independent"] = bool(torch.equal(a[1:], b[1:]) and not torch.equal(a[0], b[0]))
        return out

    print("exact", guarded(res, ["exact"], exact), flush=True)

    def pass_ms(r: int, iters: int = 30) -> float:
        return graph_time_us(lambda _i: expert.nodes_pass(xs[:r], table[:r], positions), 1, iters=iters) / 1e3

    def costs():
        out = {"step": round(graph_time_us(lambda _i: expert.step(xs[0], 0, positions, ref.slot_len), 1, iters=30) / 1e3, 4)}
        for r in (1, 2, 3, 5, 6, 8, 9, 10):
            out[f"nodes={r}"] = round(pass_ms(r), 4)
        return out

    print("cost (ms per pass), starting tiles", guarded(res, ["cost_untuned_ms"], costs), flush=True)

    def sweep():
        out = {}
        for r, bm in ((8, 128), (10, 256), (5, 128)):
            tuned, best = sg.TUNED_ROWS[bm], pass_ms(r)
            log = [["start", round(best, 4)]]
            keep = dict(tuned)
            for key in list(tuned):
                for cfg in sg.ROWS_SWEEP[bm]:
                    if cfg == keep[key]:
                        continue
                    tuned[key] = cfg
                    try:
                        t = pass_ms(r)
                    except Exception as e:  # noqa: BLE001 - a tile that does not launch is skipped
                        log.append([f"{key} {cfg}", type(e).__name__])
                        continue
                    log.append([f"{key} {cfg and tuple(cfg)}", round(t, 4)])
                    if t < best * 0.995:  # ignore differences below the timer's repeatability
                        best, keep[key] = t, cfg
                tuned[key] = keep[key]
            attn0, acfg = expert._nodes_attn, expert._nodes_attn.config
            try:
                for c in ATTN_SWEEP:
                    c = NodesAttnConfig(*c)
                    expert._nodes_attn = NodesAttention(max_nodes=PARALLEL_GRID, horizon=hz, num_heads=expert.num_heads,
                                                        head_dim=expert.head_dim, seqused_k=expert.attn.seqused_k,
                                                        config=c, pdl=expert.pdl)
                    try:  # a tile that does not fit (shared memory) is skipped, as for the GEMMs
                        t = pass_ms(r)
                    except Exception as e:  # noqa: BLE001
                        log.append([f"attention {tuple(c)}", type(e).__name__])
                        continue
                    log.append([f"attention {tuple(c)}", round(t, 4)])
                    if t < best * 0.995:
                        best, acfg, attn0 = t, c, expert._nodes_attn
            finally:  # the best tile that ran, never a failed candidate
                expert._nodes_attn = attn0
            out[f"nodes={r}"] = {"best_ms": round(best, 4), "attention": list(acfg), "log": log,
                                 "gemm": {str(k): (v and list(v)) for k, v in keep.items()}}
            print(f"sweep at {r} timesteps: {best:.4f} ms per pass, gemm {keep}, attention {tuple(acfg)}", flush=True)
            res.put(["sweep"], out)
        return out

    guarded(res, ["sweep"], sweep)  # leaves the winning tiles active
    print("cost (ms per pass), tuned tiles", guarded(res, ["cost_tuned_ms"], costs), flush=True)
    print("exact, tuned tiles", guarded(res, ["exact_tuned"], exact), flush=True)
    expert.set_schedule("euler10")

    # ------------------------------------------------------------ whole chunks through the fast lane
    def lane(name: str):
        fp = ref if name == "euler10" else Pi05FastPath.from_llm(llm, lossy=LossyConfig.parse(f"schedule={name}"))
        fp.capture(lengths)
        outs = [fp.infer(im, ids, noise=gate_noise(i, 0)) for i, (im, ids) in enumerate(prepped)]
        wall = []
        for i in range(args.iters):
            t = time.perf_counter()
            fp.infer(*prepped[i % len(prepped)])
            wall.append((time.perf_counter() - t) * 1e3)
        n = len(prepped[0][1])
        fp.infer(*prepped[0])
        stages = {k: round(v, 4) for k, v in fp.profile_stages(n).items()}
        r = {"rel_l2_vs_euler10_same_noise": pcts([dist(o, a) for o, a in zip(outs, ref_out)]), "wall_ms": pcts(wall),
             "stages_ms": stages, "graph_nodes": graph_node_counts(fp.graphs[fp.bucket(n)])}
        print(f"{name:10s} wall p50 {r['wall_ms']['p50']:.3f} ms, denoise {stages['denoise']:.3f} ms, "
              f"distance to euler10 {r['rel_l2_vs_euler10_same_noise']['p50']:.4f}", flush=True)
        return r

    for name in ["euler10", *[s for s in args.schedules.split(",") if s]]:
        try:
            get_schedule(name)
        except KeyError as e:
            print(f"skip {name}: {e}", flush=True)
            res.put(["lanes", name], {"skipped": str(e)})
            continue
        guarded(res, ["lanes", name], lambda name=name: lane(name))
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
