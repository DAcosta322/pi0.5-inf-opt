#!/usr/bin/env python
"""Parity of the vLLM pi0.5 model against the openpi JAX golden outputs (scripts/make_golden.py).

  scripts/gpu_run.sh python scripts/parity.py --eager          # internal checks (embeddings, K/V) need eager
  scripts/gpu_run.sh python scripts/parity.py                  # compiled + CUDA graphs: actions only

Reports, per sample: prompt-token and image equality, normalized-action error (rel-L2, max-abs, cosine),
final DROID-action error via the IOProcessor; for sample 0 also per-layer K/V and embedding errors.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rel_l2(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--golden", default=str(ROOT / "golden/pi05_droid_golden.npz"))
    p.add_argument("--eager", action="store_true")
    p.add_argument("--no-encoder-graph", action="store_true")
    p.add_argument("--quantization", default=None, help="e.g. fp8_per_channel (opt-in FP8 tier, prefix linears)")
    p.add_argument("--extra-compilation", default=None, help="JSON merged into compilation_config")
    p.add_argument("--save-actions", default=None, help="save our normalized actions (npz) for A/B of later arms")
    p.add_argument("--compare-actions", default=None, help="npz from --save-actions: report bit-exactness vs it")
    p.add_argument("--out", default=None, help="write the report as JSON")
    p.add_argument("--reference", default=None, help="optional second golden file (e.g. fp32 compute) to also compare")
    args = p.parse_args()

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from vllm import PoolingParams

    from pi05_vllm.engine import make_llm

    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.processor import images_to_uint8
    from pi05_vllm.samples import droid_observation, libero_observation

    g = np.load(args.golden)
    r = np.load(args.reference) if args.reference else None  # e.g. fp32-compute JAX
    meta = json.loads(str(g["meta"]))
    n = meta["num"]
    if meta.get("source") == "droid":
        from pi05_vllm.samples import droid_frames

        frames = droid_frames()
        get_obs = lambda i: frames[i]  # noqa: E731
    elif meta.get("source") == "libero":
        get_obs = libero_observation
    else:
        get_obs = droid_observation
    llm = make_llm(
        args.model,
        eager=args.eager,
        encoder_graph=not args.no_encoder_graph,
        **({"quantization": args.quantization} if args.quantization else {}),
        extra_compilation=json.loads(args.extra_compilation) if args.extra_compilation else None,
    )
    hf_config = llm.llm_engine.model_config.hf_config
    codec = Pi05DroidCodec(args.model, hf_config)
    # Gripper: the last robot dim; DROID commands it in [0, 1] (closed > 0.5), LIBERO in [-1, 1] (closed > 0).
    grip, grip_thr = codec.robot_action_dim - 1, (0.0 if codec.observation_format == "libero" else 0.5)

    captured: dict[str, torch.Tensor] = {}
    if args.eager:

        def install(model):
            # support_torch_compile replaces __call__ (no module hooks); wrap the instance's forward instead.
            inner = model.prefix_lm.forward

            def forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
                if inputs_embeds is not None:
                    captured["embeds"] = inputs_embeds.detach().float().cpu()
                return inner(input_ids, positions, intermediate_tensors, inputs_embeds)

            model.prefix_lm.forward = forward
            return True

        llm.apply_model(install)

    report: dict[str, object] = {"golden": meta, "eager": args.eager, "samples": []}
    ours: dict[str, np.ndarray] = {}
    base = np.load(args.compare_actions) if args.compare_actions else None
    for i in range(n):
        obs = get_obs(i)
        nz = g["noise"][i]
        prompt = codec.prompt(codec.observation(obs))
        tok_ok = list(prompt["prompt_token_ids"]) == g[f"tokens_{i}"].tolist()
        ours_img = images_to_uint8(prompt["multi_modal_data"]["image"], 224).numpy()
        img_diff = int(np.abs(ours_img.astype(np.int16) - g[f"images_{i}"].astype(np.int16)).max())
        params = PoolingParams(task="token_embed", extra_kwargs={"noise": nz.tolist()})
        out = llm.encode(prompt, pooling_params=params, pooling_task="token_embed", use_tqdm=False)
        a_norm = out[0].outputs.data.float().cpu().numpy()
        ref_norm = g["actions_norm"][i]
        ours[f"norm_{i}"] = a_norm
        plug = llm.encode({"data": {**obs, "noise": nz}}, pooling_task="plugin", use_tqdm=False)
        a_robot = np.asarray(plug[0].outputs["actions"])
        row = {
            "i": i,
            "prompt_len": len(prompt["prompt_token_ids"]),
            "tokens_equal": tok_ok,
            "image_max_abs_diff": img_diff,
            "norm_rel_l2": rel_l2(a_norm, ref_norm),
            "norm_max_abs": float(np.abs(a_norm - ref_norm).max()),
            "norm_cosine": cosine(a_norm, ref_norm),
            "robot_max_abs": float(np.abs(a_robot - g["actions"][i]).max()),
            "robot_rel_l2": rel_l2(a_robot, g["actions"][i]),
            "gripper_agree": float(np.mean((a_robot[:, grip] > grip_thr) == (g["actions"][i][:, grip] > grip_thr))),
        }
        if i == 0 and args.eager:
            # Re-run sample 0 last-touched: the stash holds its prefix K/V now (plugin call used the same prompt).
            pl = len(prompt["prompt_token_ids"]) + 2 * 256

            def grab(model, pl=pl):
                return model.kv_stash[:, :pl].float().cpu()

            stash = llm.apply_model(grab)[0]
            k, v = stash[..., :256].numpy(), stash[..., 256:].numpy()
            row["kv_k_cos_min"] = min(cosine(k[l], g["kv_k_0"][l]) for l in range(k.shape[0]))
            row["kv_v_cos_min"] = min(cosine(v[l], g["kv_v_0"][l]) for l in range(v.shape[0]))
            row["kv_k_rel_l2"] = [round(rel_l2(k[l], g["kv_k_0"][l]), 5) for l in range(k.shape[0])]
            row["kv_v_rel_l2"] = [round(rel_l2(v[l], g["kv_v_0"][l]), 5) for l in range(v.shape[0])]
            if "embeds" in captured:
                e = captured["embeds"][:pl].numpy()
                ge = g["embeds_0"]
                row["embed_img_rel_l2"] = rel_l2(e[:512], ge[:512])
                row["embed_text_max_abs"] = float(np.abs(e[512:] - ge[512:]).max())
        if base is not None:
            b = base[f"norm_{i}"]
            row["vs_base_bitexact"] = bool(np.array_equal(a_norm, b))
            row["vs_base_rel_l2"] = rel_l2(a_norm, b)
        if r is not None:
            ref32 = r["actions_norm"][i]
            row["vs_ref_ours_rel_l2"] = rel_l2(a_norm, ref32)  # vLLM bf16 vs fp32-compute JAX
            row["vs_ref_jax_rel_l2"] = rel_l2(ref_norm, ref32)  # JAX bf16 vs fp32-compute JAX (noise floor)
            if i == 0 and "kv_k_cos_min" in row:
                row["vs_ref_kv_v_rel_l2_ours"] = [round(rel_l2(v[l], r["kv_v_0"][l]), 5) for l in range(v.shape[0])]
                row["vs_ref_kv_v_rel_l2_jax"] = [
                    round(rel_l2(g["kv_v_0"][l], r["kv_v_0"][l]), 5) for l in range(v.shape[0])
                ]
                row["vs_ref_kv_k_rel_l2_ours"] = [round(rel_l2(k[l], r["kv_k_0"][l]), 5) for l in range(k.shape[0])]
                row["vs_ref_kv_k_rel_l2_jax"] = [
                    round(rel_l2(g["kv_k_0"][l], r["kv_k_0"][l]), 5) for l in range(k.shape[0])
                ]
                if "embeds" in captured:
                    row["vs_ref_embed_img_rel_l2_ours"] = rel_l2(e[:512], r["embeds_0"][:512])
                    row["vs_ref_embed_img_rel_l2_jax"] = rel_l2(ge[:512], r["embeds_0"][:512])
        report["samples"].append(row)
        print(json.dumps(row), flush=True)

    rows = report["samples"]
    summary = {
        "tokens_all_equal": all(x["tokens_equal"] for x in rows),
        "images_max_abs_diff": max(x["image_max_abs_diff"] for x in rows),
        "norm_rel_l2_mean": float(np.mean([x["norm_rel_l2"] for x in rows])),
        "norm_rel_l2_max": float(np.max([x["norm_rel_l2"] for x in rows])),
        "norm_cosine_min": float(np.min([x["norm_cosine"] for x in rows])),
        "robot_max_abs": float(np.max([x["robot_max_abs"] for x in rows])),
        "gripper_agree_mean": float(np.mean([x["gripper_agree"] for x in rows])),
    }
    if r is not None:
        summary["vs_ref_ours_rel_l2_mean"] = float(np.mean([x["vs_ref_ours_rel_l2"] for x in rows]))
        summary["vs_ref_jax_rel_l2_mean"] = float(np.mean([x["vs_ref_jax_rel_l2"] for x in rows]))
    if base is not None:
        summary["vs_base_all_bitexact"] = all(x["vs_base_bitexact"] for x in rows)
        summary["vs_base_rel_l2_max"] = float(np.max([x["vs_base_rel_l2"] for x in rows]))
    if args.save_actions:
        np.savez(args.save_actions, **ours)
    report["summary"] = summary
    print("SUMMARY", json.dumps(summary))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
