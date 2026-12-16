"""Phase 3 smoke run: every lever of the fast lane on real DROID frames (GPU, one engine).

  scripts/gpu_run.sh python bench/lossy_smoke.py [--frames 16] [--iters 200] [--configs "cfg1;cfg2;..."]

Per configuration (pi05_vllm/lossy.py): build and capture time, CUDA-graph kernel nodes, GPU ms per stage, wall
p50 of infer(), and the distance to the lossless fast lane under the same noise on --frames DROID 1.0.1 dev frames
(normalised actions, first 8 steps x 8 DROID dims), next to the lossless lane's own noise-to-noise distance as the
scale. Plumbing checks: the lossless lane matches the vLLM path; capturing other step grids leaves the vLLM path's
outputs unchanged; the letterbox lane falls back to all patches when a dropped row is not padding (and then matches
the lossless lane); seeded random token draws repeat. Smoke numbers, not a quality gate (scripts/dist_gate.py).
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

CONFIGS = (
    "schedule=euler5",
    "schedule=euler3",
    "schedule=euler2",
    "patches=letterbox",
    "patches=letterbox,schedule=euler5",
    "patches=letterbox,schedule=euler3",
    "patches=letterbox,tokens=random:128",
    "tokens=random:64",
    "tokens=camera0",
)
EXEC_STEPS, ROBOT_DIMS = 8, 8  # DROID executes 8 of 15 actions; 7 joint velocities + gripper


def pcts(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"p50": round(float(np.percentile(v, 50)), 4), "p90": round(float(np.percentile(v, 90)), 4),
            "p99": round(float(np.percentile(v, 99)), 4), "mean": round(float(v.mean()), 4), "n": int(v.size)}


def dist(a: np.ndarray, b: np.ndarray) -> float:
    """rel L2 over the executed steps and robot dims (normalised action space)."""
    a, b = a[:EXEC_STEPS, :ROBOT_DIMS], b[:EXEC_STEPS, :ROBOT_DIMS]
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--configs", default=";".join(CONFIGS), help="';'-separated LossyConfig specs")
    p.add_argument("--out", default=str(ROOT / "results/phase3_smoke.json"))
    args = p.parse_args()
    configs = [c for c in args.configs.split(";") if c]
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    res = Results(args.out)
    res.put(["args"], vars(args))
    guarded(res, ["status"], lambda: run(res, args, configs) or "ok")
    print("wrote", args.out)


def run(res: Results, args, configs: list[str]) -> None:
    import torch
    from vllm import PoolingParams

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath, graph_node_counts
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.sampler import get_schedule
    from pi05_vllm.samples import client_side, droid_frames, gate_noise

    t0 = time.time()
    llm = make_llm(args.model)
    res.put(["engine_load_s"], round(time.time() - t0, 1))
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    ref = Pi05FastPath.from_llm(llm)
    policy = FastDroidPolicy(ref, codec)
    expert = ref.expert
    default_table = expert.ada_table

    frames = droid_frames(args.data)[: args.frames]
    sent = [client_side(f) for f in frames]  # what the openpi DROID client sends (224x224 letterboxed)
    prepped = [policy.prepare(o) for o in sent]
    lengths = sorted({len(ids) for _, ids in prepped})
    t0 = time.time()
    ref.capture(lengths)
    res.put(["reference"], {"buckets": sorted(ref.graphs), "capture_s": round(time.time() - t0, 1),
                            "prompt_tokens": lengths})

    def vllm_actions(obs, nz):
        prompt = codec.prompt(codec.observation(obs))
        params = PoolingParams(task="token_embed", extra_kwargs={"noise": np.asarray(nz).tolist()})
        out = llm.encode(prompt, pooling_params=params, pooling_task="token_embed", use_tqdm=False)
        return out[0].outputs.data.float().cpu().numpy()

    # Reference outputs: two noises per frame (the second gives the noise-to-noise scale).
    ref_a = [ref.infer(im, ids, noise=gate_noise(i, 0)) for i, (im, ids) in enumerate(prepped)]
    ref_b = [ref.infer(im, ids, noise=gate_noise(i, 1)) for i, (im, ids) in enumerate(prepped)]
    v_before = vllm_actions(sent[0], gate_noise(0, 0))
    res.put(["plumbing", "lossless_lane_vs_vllm_bitexact"], bool(np.array_equal(v_before, ref_a[0])))
    res.put(["plumbing", "lossless_lane_vs_vllm_max_abs"], float(np.abs(v_before - ref_a[0]).max()))
    null = [dist(b, a) for a, b in zip(ref_a, ref_b)]
    res.put(["reference", "noise_to_noise_rel_l2"], pcts(null))

    def timing(fp):
        imgs, ids = prepped[0]
        for i in range(20):
            fp.infer(*prepped[i % len(prepped)])
        wall = []
        for i in range(args.iters):
            t = time.perf_counter()
            fp.infer(*prepped[i % len(prepped)])
            wall.append((time.perf_counter() - t) * 1e3)
        fp.time_gpu = True
        gpu = []
        for i in range(args.iters):
            fp.infer(*prepped[i % len(prepped)], noise=gate_noise(i, 2))
            gpu.append(fp.last_gpu_ms)
        fp.time_gpu = False
        fp.infer(imgs, ids)
        stages = {k: round(v, 4) for k, v in fp.profile_stages(len(ids)).items()}
        nodes = graph_node_counts(fp.graphs[fp.bucket(len(ids))])
        return {"wall_ms": pcts(wall), "gpu_ms": pcts(gpu), "stages_ms": stages, "graph_nodes": nodes}

    guarded(res, ["configs", "lossless"], lambda: {
        "n_img": ref.n_img, "n_enc": ref.n_enc, "steps": expert.num_steps, **timing(ref)})

    lanes = {}
    for spec in configs:
        cfg = LossyConfig.parse(spec)

        def one(cfg=cfg):
            t0 = time.time()
            fp = Pi05FastPath.from_llm(llm, lossy=cfg)
            fp.capture(lengths)
            build_s = round(time.time() - t0, 1)
            lanes[cfg.label()] = fp
            outs = [fp.infer(im, ids, noise=gate_noise(i, 0)) for i, (im, ids) in enumerate(prepped)]
            d_same = [dist(o, r) for o, r in zip(outs, ref_a)]
            sched = get_schedule(cfg.schedule)
            return {"digest": cfg.digest(), "n_img": fp.n_img, "n_enc": fp.n_enc, "max_tokens": fp.max_tokens,
                    "schedule": {"name": sched.name, "steps": sched.num_steps}, "build_capture_s": build_s,
                    "finite": bool(all(np.isfinite(o).all() for o in outs)), "fallback_calls": fp.fallback_calls,
                    "rel_l2_vs_lossless_same_noise": pcts(d_same),
                    "ratio_to_noise_scale": round(float(np.median(d_same) / max(np.median(null), 1e-12)), 4),
                    **timing(fp)}

        guarded(res, ["configs", cfg.label()], one)
        torch.cuda.synchronize()

    # ---------------------------------------------------------------- plumbing
    def plumbing():
        out = {}
        v_after = vllm_actions(sent[0], gate_noise(0, 0))
        out["vllm_unchanged_after_other_grids"] = bool(np.array_equal(v_before, v_after))
        out["default_schedule_restored"] = expert.schedule.name == "euler10" and expert.ada_table is default_table
        out["schedule_tables"] = len(expert._ada_tables)
        lb = lanes.get("patches=letterbox")
        if lb is not None:
            imgs, ids = prepped[0]
            bad = [im.copy() for im in imgs]
            bad[1][0, 0, 0] = 255  # one pixel of content in a dropped row of the wrist image
            n0 = lb.fallback_calls
            a_lb = lb.infer(bad, ids, noise=gate_noise(0, 0))
            a_ref = ref.infer(bad, ids, noise=gate_noise(0, 0))
            out["letterbox_fallback_taken"] = lb.fallback_calls == n0 + 1
            out["letterbox_fallback_matches_lossless"] = bool(np.array_equal(a_lb, a_ref))
            n1 = lb.fallback_calls
            lb.infer(imgs, ids, noise=gate_noise(0, 0))
            out["letterbox_no_fallback_on_padding"] = lb.fallback_calls == n1
        rnd = lanes.get("tokens=random:64")
        if rnd is not None:
            imgs, ids = prepped[0]
            a1 = rnd.infer(imgs, ids, noise=gate_noise(0, 0), seed=5)
            a2 = rnd.infer(imgs, ids, noise=gate_noise(0, 0), seed=5)
            a3 = rnd.infer(imgs, ids, noise=gate_noise(0, 0), seed=6)
            out["random_tokens_seeded_repeat"] = bool(np.array_equal(a1, a2))
            out["random_tokens_seed_changes_output"] = not np.array_equal(a1, a3)
        # infer_many (prefix once, denoise-only replays) == repeated infer(), for the lossless and a 3-step lane.
        imgs, ids = prepped[1]
        noises = np.stack([gate_noise(1, s) for s in range(8)])
        for label, fp in (("lossless", ref), ("schedule=euler3", lanes.get("schedule=euler3"))):
            if fp is None:
                continue
            many = fp.infer_many(imgs, ids, noises)
            single = np.stack([fp.infer(imgs, ids, noise=nz) for nz in noises])
            t = time.perf_counter()
            for _ in range(5):
                fp.infer_many(imgs, ids, np.concatenate([noises] * 8))
            per_sample = (time.perf_counter() - t) * 1e3 / (5 * 64)
            out[f"infer_many_matches_infer[{label}]"] = bool(np.array_equal(many, single))
            out[f"infer_many_ms_per_sample[{label}]"] = round(per_sample, 3)
        out["max_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        return out

    guarded(res, ["plumbing", "checks"], plumbing)


if __name__ == "__main__":
    main()
