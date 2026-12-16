#!/usr/bin/env python
"""pi05_libero on our engine: parity against the openpi JAX golden set, fast lane vs vLLM path, and latency.

  scripts/gpu_run.sh python bench/libero_parity.py [--lossy SPEC ...] [--out results/libero_parity.json]

Golden set: scripts/make_golden.py --config pi05_libero --source libero --ckpt checkpoints/openpi/pi05_libero
--out golden/pi05_libero_golden.npz (synthetic 224x224 LIBERO observations, fixed noise, 10 x 32 outputs).
Per golden sample: the vLLM path (LLM.encode) and the lossless fast lane against JAX (rel L2 and cosine of the
normalised chunk, max abs error of the [10, 7] robot actions, gripper sign agreement) and against each other.
Each --lossy lane is compared with the lossless lane on the same inputs and noise (informational: lossy lanes are
gated by R1/R2, not by parity). Latency: 1000 replays per lane on the golden prompts (prompt lengths differ from
DROID: no state tokens).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rel_l2(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_libero_vllm"))
    p.add_argument("--golden", default=str(ROOT / "golden/pi05_libero_golden.npz"))
    p.add_argument("--lossy", action="append", default=[], help="LossyConfig spec of an extra lane (repeatable)")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--out", default=str(ROOT / "results/libero_parity.json"))
    args = p.parse_args()

    import torch
    from vllm import PoolingParams

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.samples import libero_observation

    g = np.load(args.golden)
    meta = json.loads(str(g["meta"]))
    if meta.get("source") != "libero":
        raise SystemExit(f"{args.golden} is not a LIBERO golden set (source {meta.get('source')})")
    llm = make_llm(args.model)
    cfg = llm.llm_engine.model_config.hf_config
    codec = Pi05DroidCodec(args.model, cfg)
    grip = codec.robot_action_dim - 1
    lanes = {"lossless": Pi05FastPath.from_llm(llm)}
    for spec in args.lossy:
        lanes[spec] = Pi05FastPath.from_llm(llm, lossy=spec)
    policy = FastDroidPolicy(lanes["lossless"], codec)
    report: dict = {"golden": meta, "model": args.model, "horizon": cfg.action_horizon,
                    "robot_action_dim": codec.robot_action_dim, "rows": [], "lanes": {}}

    prepped = []
    for i in range(meta["num"]):
        obs, nz = libero_observation(i), g["noise"][i].astype(np.float32)
        spec = codec.prompt(codec.observation(obs))
        tok_ok = list(spec["prompt_token_ids"]) == g[f"tokens_{i}"].tolist()
        params = PoolingParams(task="token_embed", extra_kwargs={"noise": nz.tolist()})
        out = llm.encode(spec, pooling_params=params, pooling_task="token_embed", use_tqdm=False)
        a_v = out[0].outputs.data.float().cpu().numpy()
        imgs, ids = policy.prepare(obs)
        prepped.append((imgs, ids))
        a_f = lanes["lossless"].infer(imgs, ids, noise=nz)
        ref, ref_robot = g["actions_norm"][i], g["actions"][i]
        r_v, r_f = codec.actions(a_v), codec.actions(a_f)
        row = {
            "i": i, "prompt_len": len(ids), "tokens_equal": tok_ok,
            "vllm_norm_rel_l2": rel_l2(a_v, ref), "fast_norm_rel_l2": rel_l2(a_f, ref),
            "vllm_norm_cosine": cosine(a_v, ref), "fast_norm_cosine": cosine(a_f, ref),
            "vllm_robot_max_abs": float(np.abs(r_v - ref_robot).max()),
            "fast_robot_max_abs": float(np.abs(r_f - ref_robot).max()),
            "fast_vs_vllm_bitexact": bool(np.array_equal(a_f, a_v)),
            "fast_vs_vllm_rel_l2": rel_l2(a_f, a_v),
            "gripper_agree": float(np.mean((r_f[:, grip] > 0) == (ref_robot[:, grip] > 0))),
        }
        for name, lane in lanes.items():
            if name != "lossless":
                a_l = lane.infer(imgs, ids, noise=nz)
                row[f"{name}::rel_l2_vs_lossless"] = rel_l2(a_l, a_f)
                row[f"{name}::robot_max_abs_vs_lossless"] = float(np.abs(codec.actions(a_l) - r_f).max())
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
    rows = report["rows"]
    report["summary"] = {
        "tokens_equal": all(r["tokens_equal"] for r in rows),
        "vllm_norm_rel_l2_max": max(r["vllm_norm_rel_l2"] for r in rows),
        "fast_norm_rel_l2_max": max(r["fast_norm_rel_l2"] for r in rows),
        "fast_norm_cosine_min": min(r["fast_norm_cosine"] for r in rows),
        "fast_robot_max_abs": max(r["fast_robot_max_abs"] for r in rows),
        "fast_vs_vllm_bitexact": sum(r["fast_vs_vllm_bitexact"] for r in rows),
        "gripper_agree_mean": float(np.mean([r["gripper_agree"] for r in rows])),
    }
    print("summary", json.dumps(report["summary"]), flush=True)

    rng = np.random.default_rng(0)
    for name, lane in lanes.items():
        lane.capture(sorted({len(ids) for _, ids in prepped}))
        noises = rng.standard_normal((64, lane.horizon, lane.action_dim)).astype(np.float32)
        for i in range(50):
            lane.infer(*prepped[i % len(prepped)], noise=noises[i % 64])
        wall = []
        for i in range(args.iters):
            t0 = time.perf_counter()
            lane.infer(*prepped[i % len(prepped)], noise=noises[i % 64])
            wall.append((time.perf_counter() - t0) * 1e3)
        w = np.asarray(wall)
        report["lanes"][name] = {"label": lane.lossy.label(), "digest": lane.lossy.digest(),
                                 "p50_ms": float(np.percentile(w, 50)), "p90_ms": float(np.percentile(w, 90)),
                                 "p99_ms": float(np.percentile(w, 99))}
        try:  # uses the staging contents of the last infer() call
            report["lanes"][name]["stages_ms"] = lane.profile_stages(len(prepped[(args.iters - 1) % len(prepped)][1]))
        except Exception as e:  # noqa: BLE001
            report["lanes"][name]["stages_ms"] = f"unavailable: {e}"
        print(name, json.dumps(report["lanes"][name]), flush=True)
    report["max_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
