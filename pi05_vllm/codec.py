"""vLLM-free OpenPI observation/action codec for DROID and LIBERO checkpoints.

Shared by the standalone `EdgePolicy`, the WebSocket/POSIX-SHM policy server, and the vLLM `IOProcessor` plugin.
Responsibilities:
  - Validate and decode JSON base64 arrays (`decode_arrays`) using `msgpack_numpy` wire-safety checks.
  - Normalize/discretize robot state and compose PaliGemma SentencePiece prompt token IDs (`Pi05Tokenizer`).
  - Unnormalize model action chunks `[..., H, action_dim]` back to robot units `[..., H, robot_action_dim]`,
    adding delta-action state references when configured and verifying every output action is finite.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import pathlib
import types
from collections.abc import Mapping
from typing import Any

import numpy as np

from pi05_vllm.msgpack_numpy import validate_wire_dtype, validate_wire_shape
from pi05_vllm.openpi_compat import OBSERVATION_FORMATS, DroidObservation, Pi05PromptTokens, load_norm_stats

TOKENIZER_FILE = "paligemma_tokenizer.model"


def _decode_array(value: Any) -> np.ndarray:
    if isinstance(value, Mapping) and "b64" in value:
        if "shape" not in value:
            raise ValueError("b64-encoded array is missing required 'shape' field")
        b64_val = value["b64"]
        if not isinstance(b64_val, (str, bytes)):
            raise ValueError(f"b64 field must be str or bytes, got {type(b64_val).__name__}")
        try:
            raw = base64.b64decode(b64_val, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ValueError(f"invalid base64 payload: {e}") from e
        dt = validate_wire_dtype(value.get("dtype", "uint8"))
        shape = validate_wire_shape(value["shape"], dt.itemsize, len(raw))
        return np.frombuffer(raw, dtype=dt).reshape(shape)
    return np.asarray(value)


def decode_arrays(data: Mapping[str, Any]) -> dict[str, Any]:
    """JSON transport: any {"b64", "shape", "dtype"} value becomes an ndarray (images, state, noise)."""
    return {k: (_decode_array(v) if isinstance(v, Mapping) and "b64" in v else v) for k, v in data.items()}


def load_hf_config_dict(model_dir: str | os.PathLike) -> types.SimpleNamespace:
    """Read `config.json` without importing `transformers` or `vllm` (lightweight edge loader)."""
    raw = json.loads((pathlib.Path(model_dir) / "config.json").read_text())

    def wrap(obj):
        if isinstance(obj, dict):
            return types.SimpleNamespace(**{k: wrap(v) for k, v in obj.items()})
        return obj

    cfg = wrap(raw)
    # Apply defaults matching Pi05Config for any omitted fields.
    defaults = dict(
        action_dim=32, action_horizon=15, num_steps=10, robot_action_dim=8,
        delta_action_dims=0, max_token_len=200, discrete_state_input=True,
        num_images=2, observation_format="droid", norm_stats_file="norm_stats.json",
        max_prefix_len=1024, projection_dim=2048,
    )
    for k, v in defaults.items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


class Pi05Tokenizer:
    """openpi PaligemmaTokenizer (SentencePiece) without the padding."""

    def __init__(self, model_file: str, max_len: int):
        import sentencepiece

        self.sp = sentencepiece.SentencePieceProcessor(model_file=model_file)
        self.max_len = max_len
        # Cached task tokens + per-value state tokens, verified against the full encoder at construction
        # (falls back to pi05_prompt_token_ids if the verification fails).
        self.composer = Pi05PromptTokens(self.encode, max_len)

    def encode(self, text: str, add_bos: bool) -> list[int]:
        return self.sp.encode(text, add_bos=add_bos)

    def prompt_ids(self, prompt: str, normalized_state: np.ndarray | None) -> list[int]:
        return self.composer(prompt, normalized_state)


class Pi05DroidCodec:
    """Model-independent openpi pre/post-processing, shared by the standalone edge engine, the IOProcessor, and the
    websocket/SHM servers. The observation format (DROID or LIBERO) and whether the prompt carries the state come from
    the checkpoint's config."""

    def __init__(self, model_dir: str, hf_config=None):
        if hf_config is None:
            hf_config = load_hf_config_dict(model_dir)
        self.hf_config = hf_config
        self.tokenizer = Pi05Tokenizer(os.path.join(model_dir, TOKENIZER_FILE), hf_config.max_token_len)
        self.norm_stats = load_norm_stats(os.path.join(model_dir, hf_config.norm_stats_file))
        self.robot_action_dim = hf_config.robot_action_dim
        self.delta_action_dims = int(getattr(hf_config, "delta_action_dims", 0) or 0)
        self.observation_format = getattr(hf_config, "observation_format", "droid") or "droid"
        self.observation_type = OBSERVATION_FORMATS[self.observation_format]
        self.discrete_state_input = bool(getattr(hf_config, "discrete_state_input", True))

    def observation(self, data: Mapping[str, Any]) -> DroidObservation:
        obs = decode_arrays(data)
        if obs.get("prompt") is None:
            raise ValueError("pi05_droid: 'prompt' is required")
        return self.observation_type.from_openpi_dict(obs)

    def prompt(self, obs: DroidObservation) -> dict[str, Any]:
        # discrete_state_input=False (pi05_libero): openpi's TokenizePrompt drops the state (pi0 prompt format).
        state = self.norm_stats["state"].normalize(obs.state()) if self.discrete_state_input else None
        token_ids = self.tokenizer.prompt_ids(obs.prompt, state)
        return {"prompt_token_ids": token_ids, "multi_modal_data": {"image": obs.images()}}

    def prompt_ids_only(self, obs: DroidObservation) -> list[int]:
        """Tokenize without resizing images on CPU (for GPU-side preprocessing in the edge runtime)."""
        state = self.norm_stats["state"].normalize(obs.state()) if self.discrete_state_input else None
        return self.tokenizer.prompt_ids(obs.prompt, state)

    def delta_reference(self, obs: DroidObservation) -> np.ndarray:
        """The state AbsoluteActions adds: openpi's output transforms see the normalized input state unnormalized
        again (Unnormalize acts on 'state' too), so this is the round trip of the raw state, not the raw state."""
        stats = self.norm_stats["state"]
        state = obs.state()
        normalized = stats.normalize(state)
        padded = np.zeros(max(len(state), stats.q01.shape[-1]), dtype=normalized.dtype)
        padded[: len(state)] = normalized
        return stats.unnormalize(padded)[: len(state)]

    def actions(self, model_actions: np.ndarray, obs: DroidObservation | None = None) -> np.ndarray:
        """[..., H, action_dim] normalized model output -> [..., H, robot_action_dim] robot actions."""
        out = self.norm_stats["actions"].unnormalize(np.asarray(model_actions))[..., : self.robot_action_dim]
        if self.delta_action_dims:
            if obs is None:
                raise ValueError("this checkpoint predicts joint positions relative to the state: pass the observation")
            d = self.delta_action_dims
            out = np.array(out, dtype=np.float64)
            out[..., :d] += self.delta_reference(obs)[:d]
        if not np.isfinite(out).all():
            raise RuntimeError("non-finite robot actions produced")
        return out
