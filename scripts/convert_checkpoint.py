#!/usr/bin/env python
"""Convert an openpi pi0.5 JAX checkpoint into a vLLM model directory for pi05_vllm.

Two stages, because they need different environments:

  weights   (.venv-openpi: orbax/JAX)  orbax params -> safetensors with vLLM/HF-style names.
            Params are restored as bf16 by orbax, exactly as openpi inference does
            (policy_config.create_trained_policy: restore_params(..., dtype=bfloat16)).
            Every source array must be consumed; the mapping is explicit and checked.
  finalize  (.venv: transformers 5 + pi05_vllm)  config.json, HF tokenizer (+ "<image>" = 257152),
            the SentencePiece model, and norm_stats.json.

scripts/convert_checkpoint.sh runs both.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

SHARD_BYTES = 2 * 1024**3


# ----------------------------------------------------------------------------- stage 1: weights


def _flatten(tree, prefix=()):
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from _flatten(value, (*prefix, key))
        else:
            yield "/".join((*prefix, key)), value


def map_params(P: dict, torch) -> dict:
    """P: flat {"PaliGemma/img/...": torch tensor}. Returns {vllm name: tensor}. Pops every consumed key."""
    out = {}

    def take(key):
        return P.pop(key)

    # --- SigLIP So400m/14 (big_vision ViT, pool_type="none") + head (= PaliGemma projector)
    img = "PaliGemma/img/"
    vt = "vision_tower.vision_model."
    out[vt + "embeddings.patch_embedding.weight"] = take(img + "embedding/kernel").permute(3, 2, 0, 1)  # HWIO -> OIHW
    out[vt + "embeddings.patch_embedding.bias"] = take(img + "embedding/bias")
    pos = take(img + "pos_embedding")
    out[vt + "embeddings.position_embedding.weight"] = pos.reshape(pos.shape[-2], pos.shape[-1])
    enc = img + "Transformer/encoderblock/"
    ln0s, ln0b = take(enc + "LayerNorm_0/scale"), take(enc + "LayerNorm_0/bias")
    ln1s, ln1b = take(enc + "LayerNorm_1/scale"), take(enc + "LayerNorm_1/bias")
    attn = enc + "MultiHeadDotProductAttention_0/"
    qkv = {
        n: (take(attn + f"{j}/kernel"), take(attn + f"{j}/bias"))
        for n, j in (("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value"))
    }
    out_k, out_b = take(attn + "out/kernel"), take(attn + "out/bias")
    fc1k, fc1b = take(enc + "MlpBlock_0/Dense_0/kernel"), take(enc + "MlpBlock_0/Dense_0/bias")
    fc2k, fc2b = take(enc + "MlpBlock_0/Dense_1/kernel"), take(enc + "MlpBlock_0/Dense_1/bias")
    num_vit_layers, width = ln0s.shape
    for i in range(num_vit_layers):
        p = f"{vt}encoder.layers.{i}."
        out[p + "layer_norm1.weight"], out[p + "layer_norm1.bias"] = ln0s[i], ln0b[i]
        out[p + "layer_norm2.weight"], out[p + "layer_norm2.bias"] = ln1s[i], ln1b[i]
        for n, (k, b) in qkv.items():  # kernel [D, heads, head_dim] -> Linear [heads*head_dim, D]
            out[p + f"self_attn.{n}.weight"] = k[i].reshape(width, -1).T
            out[p + f"self_attn.{n}.bias"] = b[i].reshape(-1)
        out[p + "self_attn.out_proj.weight"] = out_k[i].reshape(-1, width).T  # [heads, head_dim, D]
        out[p + "self_attn.out_proj.bias"] = out_b[i]
        out[p + "mlp.fc1.weight"], out[p + "mlp.fc1.bias"] = fc1k[i].T, fc1b[i]
        out[p + "mlp.fc2.weight"], out[p + "mlp.fc2.bias"] = fc2k[i].T, fc2b[i]
    out[vt + "post_layernorm.weight"] = take(img + "Transformer/encoder_norm/scale")
    out[vt + "post_layernorm.bias"] = take(img + "Transformer/encoder_norm/bias")
    out["multi_modal_projector.weight"] = take(img + "head/kernel").T
    out["multi_modal_projector.bias"] = take(img + "head/bias")

    # --- Gemma-2B prefix (config 0) and Gemma-300M action expert (config 1, "_1" suffix)
    llm = "PaliGemma/llm/"
    lay = llm + "layers/"
    out["prefix_lm.embed_tokens.weight"] = take(llm + "embedder/input_embedding")
    out["prefix_lm.norm.weight"] = take(llm + "final_norm/scale")
    for tower, sfx in (("prefix_lm", ""), ("expert", "_1")):
        q = take(lay + f"attn/q_einsum{sfx}/w")  # [L, heads, D, head_dim]
        kv = take(lay + f"attn/kv_einsum{sfx}/w")  # [L, 2, kv_heads, D, head_dim]
        o = take(lay + f"attn/attn_vec_einsum{sfx}/w")  # [L, heads, head_dim, D]
        gating = take(lay + f"mlp{sfx}/gating_einsum")  # [L, 2, D, F]
        linear = take(lay + f"mlp{sfx}/linear")  # [L, F, D]
        if tower == "prefix_lm":
            norm_attn = take(lay + "pre_attention_norm/scale")
            norm_ffw = take(lay + "pre_ffw_norm/scale")
        else:
            ada_attn = (take(lay + "pre_attention_norm_1/Dense_0/kernel"), take(lay + "pre_attention_norm_1/Dense_0/bias"))
            ada_ffw = (take(lay + "pre_ffw_norm_1/Dense_0/kernel"), take(lay + "pre_ffw_norm_1/Dense_0/bias"))
        num_layers, num_heads, d_model, head_dim = q.shape
        for i in range(num_layers):
            p = f"{tower}.layers.{i}."
            out[p + "self_attn.q_proj.weight"] = q[i].permute(0, 2, 1).reshape(num_heads * head_dim, d_model)
            out[p + "self_attn.k_proj.weight"] = kv[i, 0].permute(0, 2, 1).reshape(-1, d_model)
            out[p + "self_attn.v_proj.weight"] = kv[i, 1].permute(0, 2, 1).reshape(-1, d_model)
            out[p + "self_attn.o_proj.weight"] = o[i].reshape(num_heads * head_dim, d_model).T
            out[p + "mlp.gate_proj.weight"] = gating[i, 0].T
            out[p + "mlp.up_proj.weight"] = gating[i, 1].T
            out[p + "mlp.down_proj.weight"] = linear[i].T
            if tower == "prefix_lm":
                out[p + "input_layernorm.weight"] = norm_attn[i]
                out[p + "post_attention_layernorm.weight"] = norm_ffw[i]
            else:
                out[p + "input_layernorm.dense.weight"] = ada_attn[0][i].T  # [D, 3D] -> Linear [3D, D]
                out[p + "input_layernorm.dense.bias"] = ada_attn[1][i]
                out[p + "post_attention_layernorm.dense.weight"] = ada_ffw[0][i].T
                out[p + "post_attention_layernorm.dense.bias"] = ada_ffw[1][i]
    out["expert.norm.dense.weight"] = take(llm + "final_norm_1/Dense_0/kernel").T
    out["expert.norm.dense.bias"] = take(llm + "final_norm_1/Dense_0/bias")

    # --- action / time heads (pi05)
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        out[f"expert.{name}.weight"] = take(f"{name}/kernel").T
        out[f"expert.{name}.bias"] = take(f"{name}/bias")

    if P:
        raise KeyError(f"unconsumed checkpoint arrays: {sorted(P)}")
    return {k: v.contiguous() for k, v in out.items()}


def stage_weights(args) -> None:
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax.numpy as jnp
    import ml_dtypes
    import numpy as np
    import torch
    from safetensors.torch import save_file

    from openpi.models.model import restore_params

    src = pathlib.Path(args.src) / "params"
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jdtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    print(f"restoring {src} as {args.dtype} ...", flush=True)
    params = restore_params(src, restore_type=np.ndarray, dtype=jdtype)

    def to_torch(a: np.ndarray):
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(np.ascontiguousarray(a).view(np.uint16)).view(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    flat = {k: to_torch(v) for k, v in _flatten(params)}
    del params
    print(f"{len(flat)} arrays, {sum(t.numel() for t in flat.values()) / 1e9:.3f} B params", flush=True)
    tensors = map_params(flat, torch)

    shards, current, size = [], {}, 0
    for name in sorted(tensors):
        t = tensors[name]
        nbytes = t.numel() * t.element_size()
        if current and size + nbytes > SHARD_BYTES:
            shards.append(current)
            current, size = {}, 0
        current[name] = t
        size += nbytes
    shards.append(current)
    weight_map = {}
    for i, shard in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(out_dir / fname), metadata={"format": "pt"})
        weight_map.update({name: fname for name in shard})
        print(f"wrote {fname} ({len(shard)} tensors)", flush=True)
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1)
    )
    print(f"{len(tensors)} tensors, {total / 1e9:.2f} GB -> {out_dir}")


# ----------------------------------------------------------------------------- stage 2: finalize


def stage_finalize(args) -> None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from pi05_vllm import ARCH
    from pi05_vllm.config import Pi05Config

    src = pathlib.Path(args.src)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = Pi05Config(
        action_horizon=args.action_horizon,
        delta_action_dims=args.delta_action_dims,
        robot_action_dim=args.robot_action_dim,
        discrete_state_input=bool(args.discrete_state_input),
        observation_format=args.observation_format,
        architectures=[ARCH],
        dtype="bfloat16",
    )
    config.save_pretrained(out_dir)

    # Tokenizer: openpi's PaliGemma SentencePiece model, plus "<image>" as id 257152 so the placeholder token
    # passes vLLM's token-id validation. The IOProcessor tokenizes with SentencePiece directly (exact openpi ids).
    sp_model = pathlib.Path(args.tokenizer)
    shutil.copy(sp_model, out_dir / "paligemma_tokenizer.model")
    from transformers import GemmaTokenizer

    # transformers 5: build the tokenizers backend from the SentencePiece proto (vocab_file= alone is ignored).
    tok = GemmaTokenizer(**GemmaTokenizer.convert_to_native_format(vocab_file=str(sp_model)), add_bos_token=True)
    tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
    image_id = tok.convert_tokens_to_ids("<image>")
    if image_id != config.image_token_index:
        raise ValueError(f"<image> got id {image_id}, expected {config.image_token_index}")
    tok.save_pretrained(out_dir)

    norm_stats = src / "assets" / args.asset_id / "norm_stats.json"
    shutil.copy(norm_stats, out_dir / config.norm_stats_file)
    print(f"finalized {out_dir}: config.json, tokenizer (<image>={image_id}), norm_stats.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    w = sub.add_parser("weights")
    w.add_argument("--src", required=True, help="openpi checkpoint dir (contains params/ and assets/)")
    w.add_argument("--out", required=True)
    w.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    f = sub.add_parser("finalize")
    f.add_argument("--src", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--tokenizer", required=True, help="paligemma_tokenizer.model")
    f.add_argument("--asset-id", default="droid")
    f.add_argument("--action-horizon", type=int, default=15)
    f.add_argument("--delta-action-dims", type=int, default=0,
                   help="7 for joint-position checkpoints (openpi DeltaActions mask make_bool_mask(7, -1))")
    f.add_argument("--robot-action-dim", type=int, default=8, help="8 for DROID (DroidOutputs), 7 for LIBERO")
    f.add_argument("--discrete-state-input", type=int, choices=(0, 1), default=1,
                   help="openpi Pi0Config.discrete_state_input: 1 for pi05_droid, 0 for pi05_libero")
    f.add_argument("--observation-format", choices=("droid", "libero"), default="droid")
    args = parser.parse_args()
    {"weights": stage_weights, "finalize": stage_finalize}[args.stage](args)


if __name__ == "__main__":
    main()
