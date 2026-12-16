#!/usr/bin/env python
"""Golden reference outputs from openpi (JAX) for the parity tests. Run in .venv-openpi:

  scripts/gpu_run.sh .venv-openpi/bin/python scripts/make_golden.py            # JAX on the GPU
  JAX_PLATFORMS=cpu .venv-openpi/bin/python scripts/make_golden.py             # or on the CPU

Saves, per sample i (pi05_vllm.samples.droid_observation(i), noise(i)):
  tokens_i         valid prompt token ids (openpi PaligemmaTokenizer)
  images_i         [2, 224, 224, 3] uint8 after DroidInputs + ResizeImages
  actions_norm     [N, H, 32] fp32 model output (normalized space), same noise
  actions          [N, H, 8]  Policy.infer output (unnormalized DROID actions)
and for sample 0 the compacted prefix (valid tokens only, image 0 | image 1 | text):
  embeds_0         [P, 2048] prefix token embeddings (input of the Gemma prefix), fp32
  kv_k_0, kv_v_0   [L, P, 256] per-layer post-RoPE K and V, fp32
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints/openpi/pi05_droid"))
    p.add_argument("--out", default=str(ROOT / "golden/pi05_droid_golden.npz"))
    p.add_argument("--num", type=int, default=8)
    p.add_argument("--source", choices=["synthetic", "droid", "libero"], default="synthetic",
                   help="droid: real DROID-100 frames from data/droid_frames.npz (scripts/fetch_droid_frames.py); "
                   "libero: synthetic LIBERO-format observations (samples.libero_observation), for --config pi05_libero")
    p.add_argument("--config", default="pi05_droid", help="openpi train config (pi05_libero for the LIBERO checkpoint)")
    p.add_argument(
        "--compute-dtype",
        choices=["bfloat16", "float32"],
        default="bfloat16",
        help="float32: same bf16-rounded weights as deployment, fp32 activations and full-precision matmuls "
        "(a reference for the bf16 noise floor)",
    )
    p.add_argument("--frames-file", default=None, help="DROID frames npz for --source droid / --gate-seeds")
    p.add_argument("--gate-seeds", type=int, default=0,
                   help="instead of goldens: Policy.infer robot actions for DROID frames x gate noises "
                   "(scripts/fp8_gate.py format, robot [frames, seeds, 15, 8])")
    args = p.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np

    from openpi.models import model as _model
    from openpi.models import pi0 as _pi0
    from openpi.policies import policy_config
    from openpi.training import config as _config

    from pi05_vllm.samples import droid_observation, libero_observation, noise as _noise

    print("jax devices:", jax.devices(), flush=True)
    cfg = _config.get_config(args.config)
    horizon = cfg.model.action_horizon
    noise = lambda i: _noise(i, horizon)  # noqa: E731
    if args.compute_dtype == "float32":
        import dataclasses

        jax.config.update("jax_default_matmul_precision", "highest")  # no TF32
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, dtype="float32"))
    policy = policy_config.create_trained_policy(cfg, args.ckpt)
    model = policy._model

    if args.gate_seeds:
        from pi05_vllm.samples import droid_frames, gate_noise

        frames = droid_frames(args.frames_file)[: args.num]
        robot = np.zeros((len(frames), args.gate_seeds, 15, 8))
        for i, obs in enumerate(frames):
            for s in range(args.gate_seeds):
                robot[i, s] = np.asarray(policy.infer(obs, noise=gate_noise(i, s))["actions"])
        tier = f"jax-{'fp32' if args.compute_dtype == 'float32' else 'bf16'}"
        np.savez(args.out, robot=robot, tier=tier, prompts=np.asarray([f["prompt"] for f in frames]))
        print(f"{tier}: {robot.shape} -> {args.out}")
        return

    def prefix_kv(observation):
        observation = _model.preprocess_observation(None, observation, train=False)
        tokens, mask, ar_mask = model.embed_prefix(observation)
        attn_mask = _pi0.make_attn_mask(mask, ar_mask)
        positions = jnp.cumsum(mask, axis=1) - 1
        _, kv_cache = model.PaliGemma.llm([tokens, None], mask=attn_mask, positions=positions)
        return tokens, mask, kv_cache

    out: dict[str, object] = {}
    actions_norm, actions, infer_ms = [], [], []
    if args.source == "droid":
        from pi05_vllm.samples import droid_frames

        frames = droid_frames(args.frames_file)
        args.num = min(args.num, len(frames))
        get_obs = lambda i: frames[i]  # noqa: E731
    elif args.source == "libero":
        get_obs = libero_observation
    else:
        get_obs = droid_observation
    for i in range(args.num):
        obs = get_obs(i)
        nz = noise(i)
        inputs = policy._input_transform(jax.tree.map(lambda x: x, obs))
        valid = np.asarray(inputs["tokenized_prompt_mask"], dtype=bool)
        out[f"tokens_{i}"] = np.asarray(inputs["tokenized_prompt"])[valid].astype(np.int32)
        imgs = inputs["image"]
        out[f"images_{i}"] = np.stack([np.asarray(imgs["base_0_rgb"]), np.asarray(imgs["left_wrist_0_rgb"])])
        batched = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        observation = _model.Observation.from_dict(batched)
        a_norm = policy._sample_actions(jax.random.key(0), observation, noise=jnp.asarray(nz)[None])
        actions_norm.append(np.asarray(a_norm[0], dtype=np.float32))
        t = time.monotonic()
        res = policy.infer(obs, noise=nz)
        infer_ms.append((time.monotonic() - t) * 1e3)
        actions.append(np.asarray(res["actions"]))
        print(f"sample {i}: {len(out[f'tokens_{i}'])} text tokens, infer {infer_ms[-1]:.1f} ms", flush=True)
        if i == 0:
            tokens, mask, kv_cache = prefix_kv(observation)
            keep = np.asarray(mask[0], dtype=bool)
            out["embeds_0"] = np.asarray(tokens[0], dtype=np.float32)[keep]
            k, v = kv_cache  # [L, B, S, K, H]
            out["kv_k_0"] = np.asarray(k[:, 0, :, 0, :], dtype=np.float32)[:, keep]
            out["kv_v_0"] = np.asarray(v[:, 0, :, 0, :], dtype=np.float32)[:, keep]
            print("prefix", out["embeds_0"].shape, "kv", out["kv_k_0"].shape, flush=True)
    out["actions_norm"] = np.stack(actions_norm)
    out["actions"] = np.stack(actions)
    out["noise"] = np.stack([noise(i) for i in range(args.num)])
    out["meta"] = np.array(
        json.dumps(
            {
                "platform": str(jax.devices()[0].platform),
                "device": str(jax.devices()[0]),
                "jax": jax.__version__,
                "infer_ms": infer_ms,
                "num": args.num,
                "source": args.source,
                "config": args.config,
                "compute_dtype": args.compute_dtype,
            }
        )
    )
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print("saved", path, "normalized vs unnormalized check:", np.abs(out["actions"]).max())


if __name__ == "__main__":
    main()
