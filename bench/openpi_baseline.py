#!/usr/bin/env python
"""openpi reference latency on the same GPU (run with .venv-openpi/bin/python).

  scripts/gpu_run.sh .venv-openpi/bin/python bench/openpi_baseline.py --backend jax
  scripts/gpu_run.sh .venv-openpi/bin/python bench/openpi_baseline.py --backend pytorch

Same observations as bench/profile_phases.py (client-side 224x224 resize, as openpi's DROID client sends).
Reports Policy.infer wall time (transforms + model + output transforms, what a policy server spends per
request) and model-only time (sample_actions with an explicit device sync; openpi's own `infer_ms` stops the
clock before the asynchronous device work finishes).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stats(v):
    v = sorted(v)
    q = lambda f: round(v[min(len(v) - 1, int(f * (len(v) - 1)))], 3)  # noqa: E731
    return {"p50": round(statistics.median(v), 3), "p90": q(0.9), "p99": q(0.99), "min": round(v[0], 3), "n": len(v)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["jax", "pytorch"], default="jax")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--out", default=None)
    p.add_argument("--parity", default=None, help="golden npz: also report this backend's action error vs JAX")
    args = p.parse_args()

    import jax

    from openpi.models import model as _model
    from openpi.policies import policy_config
    from openpi.training import config as _config

    from pi05_vllm.samples import client_side, droid_observation

    ckpt = args.checkpoint or str(
        ROOT / "checkpoints/openpi" / ("pi05_droid" if args.backend == "jax" else "pi05_droid_pytorch")
    )
    t0 = time.perf_counter()
    policy = policy_config.create_trained_policy(
        _config.get_config("pi05_droid"), ckpt, pytorch_device="cuda" if args.backend == "pytorch" else None
    )
    load_s = time.perf_counter() - t0
    obs = [client_side(droid_observation(i)) for i in range(8)]

    t0 = time.perf_counter()
    policy.infer(obs[0])
    first_s = time.perf_counter() - t0  # includes jit / torch.compile (max-autotune for PyTorch)
    for i in range(args.warmup):
        policy.infer(obs[i % 8])

    wall = []
    for i in range(args.iters):
        t = time.perf_counter()
        out = policy.infer(obs[i % 8])
        wall.append((time.perf_counter() - t) * 1e3)
    assert out["actions"].shape == (15, 8), out["actions"].shape

    # Model only: the same steps as Policy.infer up to sample_actions, then a blocking wait.
    inputs = policy._input_transform(jax.tree.map(lambda x: x, obs[0]))
    if args.backend == "jax":
        import jax.numpy as jnp

        batched = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        observation = _model.Observation.from_dict(batched)
        rng = jax.random.key(0)

        def run():
            jax.block_until_ready(policy._sample_actions(rng, observation))
    else:
        import torch

        batched = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to("cuda")[None, ...], inputs)
        observation = _model.Observation.from_dict(batched)

        def run():
            policy._sample_actions("cuda", observation)
            torch.cuda.synchronize()

    for _ in range(args.warmup):
        run()
    model = []
    for _ in range(args.iters):
        t = time.perf_counter()
        run()
        model.append((time.perf_counter() - t) * 1e3)

    parity = None
    if args.parity:
        import json as _json

        from pi05_vllm.samples import noise as sample_noise

        g = np.load(args.parity)
        n = _json.loads(str(g["meta"]))["num"]
        rel = lambda a, b: float(np.linalg.norm(np.float64(a) - b) / np.linalg.norm(np.float64(b)))  # noqa: E731
        robot, norm = [], []
        for i in range(n):
            o = droid_observation(i)
            nz = sample_noise(i)
            robot.append(rel(policy.infer(o, noise=nz)["actions"], g["actions"][i]))
            inp = policy._input_transform(jax.tree.map(lambda x: x, o))
            if args.backend == "jax":
                b = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inp)
                a = np.asarray(policy._sample_actions(rng, _model.Observation.from_dict(b), noise=jnp.asarray(nz)[None]))
            else:
                b = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to("cuda")[None, ...], inp)
                a = policy._sample_actions(
                    "cuda", _model.Observation.from_dict(b), noise=torch.from_numpy(nz).to("cuda")[None]
                )
                a = a.float().cpu().numpy()
            norm.append(rel(a[0], g["actions_norm"][i]))
        parity = {
            "golden": args.parity,
            "norm_rel_l2_mean": float(np.mean(norm)),
            "norm_rel_l2_max": float(np.max(norm)),
            "robot_rel_l2_mean": float(np.mean(robot)),
            "per_sample_norm_rel_l2": [round(x, 5) for x in norm],
        }

    report = {
        "backend": args.backend,
        "checkpoint": ckpt,
        "device": str(jax.devices()[0]) if args.backend == "jax" else "cuda",
        "load_s": round(load_s, 1),
        "first_call_s": round(first_s, 1),
        "infer_wall_ms": stats(wall),
        "model_only_ms": stats(model),
        "parity_vs_golden": parity,
    }
    print(json.dumps(report, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
