#!/usr/bin/env python
"""End-to-end smoke test: load pi05_droid in vLLM, run a few synthetic DROID observations, time them.

  srun -p gpu --gres=gpu:1 .venv/bin/python scripts/smoke_test.py --model checkpoints/pi05_droid_vllm --eager
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import numpy as np


def make_obs(rng: np.random.Generator, seed: int | None = 0) -> dict:
    obs = {
        "observation/exterior_image_1_left": rng.integers(0, 256, (180, 320, 3), dtype=np.uint8),
        "observation/wrist_image_left": rng.integers(0, 256, (180, 320, 3), dtype=np.uint8),
        "observation/joint_position": rng.uniform(-1.0, 1.0, 7),
        "observation/gripper_position": rng.uniform(0.0, 1.0, 1),
        "prompt": "pick up the red cup and put it in the bowl",
    }
    if seed is not None:
        obs["seed"] = seed
    return obs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/pi05_droid_vllm")
    p.add_argument("--eager", action="store_true", help="enforce_eager (no torch.compile / vLLM CUDA graphs)")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--capture-sizes", default="528:784:16", help="prefix CUDA-graph token sizes start:stop:step")
    args = p.parse_args()
    a, b, c = (int(x) for x in args.capture_sizes.split(":"))
    compilation_config = None if args.eager else {"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": list(range(a, b, c))}

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        runner="pooling",
        io_processor_plugin="pi05_droid",
        dtype="bfloat16",
        max_model_len=args.max_tokens,
        max_num_batched_tokens=args.max_tokens,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=0,
        gpu_memory_utilization=0.3,
        enforce_eager=args.eager,
        compilation_config=compilation_config,
        disable_log_stats=True,
    )
    print(f"engine ready in {time.perf_counter() - t0:.1f}s", flush=True)

    rng = np.random.default_rng(0)
    obs = make_obs(rng)

    def infer(o):
        out = llm.encode({"data": o}, pooling_task="plugin", use_tqdm=False)
        return np.asarray(out[0].outputs["actions"])

    a1 = infer(obs)
    a2 = infer(obs)
    print("actions shape", a1.shape, "finite", np.isfinite(a1).all())
    print("first action", np.round(a1[0], 4))
    print("same seed -> identical:", np.array_equal(a1, a2))
    a3 = infer({**obs, "seed": 1})
    print("different seed -> max |diff|:", float(np.abs(a1 - a3).max()))

    lat = []
    for i in range(args.iters):
        o = make_obs(rng, seed=i)
        t = time.perf_counter()
        infer(o)
        lat.append((time.perf_counter() - t) * 1e3)
    lat.sort()
    print(
        f"end-to-end latency over {len(lat)} iters: p50 {statistics.median(lat):.2f} ms, "
        f"min {lat[0]:.2f}, max {lat[-1]:.2f}"
    )


if __name__ == "__main__":
    main()
