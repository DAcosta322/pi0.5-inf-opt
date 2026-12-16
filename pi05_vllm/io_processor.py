"""IOProcessor plugin `pi05_droid`: openpi DROID observations in, unnormalized DROID actions out.
(LIBERO checkpoints, config observation_format="libero": libero_policy observations in, [H, 7] actions out.)

Request data (offline `LLM.encode({"data": obs}, pooling_task="plugin")`, or the `data` field of
POST /pooling) is an openpi DROID observation dict:
    observation/exterior_image_1_left  uint8 HxWx3 (array, nested list, or {"b64", "shape", "dtype"})
    observation/wrist_image_left       same
    observation/joint_position         7 floats
    observation/gripper_position       1 float
    prompt                             str
optional:
    noise   [action_horizon][action_dim] floats (exact initial noise, for parity tests)
    seed    int (per-request noise seed)

Pre-processing mirrors openpi's DROID policy (DroidInputs -> quantile Normalize -> pi05 TokenizePrompt
with the discretized state); post-processing mirrors Unnormalize -> [AbsoluteActions] -> DroidOutputs ([..., :8]).
AbsoluteActions applies to joint-position checkpoints only (config delta_action_dims > 0).
"""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vllm.config import VllmConfig
from vllm.inputs import PromptType
from vllm.outputs import PoolingRequestOutput
from vllm.plugins.io_processors.interface import IOProcessor
from vllm.pooling_params import PoolingParams

from pi05_vllm.openpi_compat import OBSERVATION_FORMATS, DroidObservation, Pi05PromptTokens, load_norm_stats
from pi05_vllm.pooler import POOLING_TASK

TOKENIZER_FILE = "paligemma_tokenizer.model"


def io_processor_qualname() -> str:
    return "pi05_vllm.io_processor.Pi05DroidIOProcessor"


def _decode_array(value: Any) -> np.ndarray:
    if isinstance(value, Mapping) and "b64" in value:
        raw = base64.b64decode(value["b64"])
        return np.frombuffer(raw, dtype=np.dtype(value.get("dtype", "uint8"))).reshape(value["shape"])
    return np.asarray(value)


def decode_arrays(data: Mapping[str, Any]) -> dict[str, Any]:
    """JSON transport: any {"b64", "shape", "dtype"} value becomes an ndarray (images, state, noise)."""
    return {k: (_decode_array(v) if isinstance(v, Mapping) and "b64" in v else v) for k, v in data.items()}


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
    """Model-independent openpi pre/post-processing, shared by the IOProcessor and the websocket server. The
    observation format (DROID or LIBERO) and whether the prompt carries the state come from the checkpoint's config."""

    def __init__(self, model_dir: str, hf_config):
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

    def delta_reference(self, obs: DroidObservation) -> np.ndarray:
        """The state AbsoluteActions adds: openpi's output transforms see the normalized input state unnormalized
        again (Unnormalize acts on "state" too), so this is the round trip of the raw state, not the raw state."""
        stats = self.norm_stats["state"]
        state = obs.state()
        normalized = stats.normalize(state)
        # openpi pads the normalized state to the model's action dim (PadStatesAndActions) before the output chain
        # unnormalizes it with the full-width stats; only the first len(state) entries are used.
        padded = np.zeros(max(len(state), stats.q01.shape[-1]), dtype=normalized.dtype)
        padded[: len(state)] = normalized
        return stats.unnormalize(padded)[: len(state)]

    def actions(self, model_actions: np.ndarray, obs: DroidObservation | None = None) -> np.ndarray:
        """[..., H, action_dim] normalized model output -> [..., H, 8] robot actions (openpi Unnormalize,
        AbsoluteActions for joint-position checkpoints, DroidOutputs). `obs` is needed only when
        delta_action_dims > 0."""
        out = self.norm_stats["actions"].unnormalize(np.asarray(model_actions))[..., : self.robot_action_dim]
        if self.delta_action_dims:
            if obs is None:
                raise ValueError("this checkpoint predicts joint positions relative to the state: pass the observation")
            d = self.delta_action_dims
            out = np.array(out, dtype=np.float64)
            out[..., :d] += self.delta_reference(obs)[:d]
        return out


class Pi05DroidIOProcessor(IOProcessor[dict, dict]):
    def __init__(self, vllm_config: VllmConfig, renderer):
        super().__init__(vllm_config, renderer)
        model_config = vllm_config.model_config
        self.codec = Pi05DroidCodec(model_config.model, model_config.hf_config)
        self._pending_extra: dict[str, Any] | None = None
        # Joint-position checkpoints: the observation each request's actions are relative to, by request id
        # (online requests carry one; LLM.encode passes None to both hooks and runs one request at a time).
        self._observations: dict[str | None, DroidObservation] = {}

    def parse_data(self, data: object) -> dict:
        if not isinstance(data, Mapping):
            raise ValueError("pi05_droid expects an openpi DROID observation dict")
        return dict(data)

    def pre_process(self, prompt: dict, request_id: str | None = None, **kwargs) -> PromptType | Sequence[PromptType]:
        prompt = decode_arrays(prompt)
        extra: dict[str, Any] = {}
        if prompt.get("noise") is not None:
            extra["noise"] = np.asarray(prompt["noise"], dtype=np.float32).tolist()
        if prompt.get("seed") is not None:
            extra["seed"] = int(prompt["seed"])
        # Handed to the merge_pooling_params() call that vLLM makes right after pre_process (same thread, no await).
        self._pending_extra = extra or None
        obs = self.codec.observation(prompt)
        if self.codec.delta_action_dims:
            self._observations[request_id] = obs
        return self.codec.prompt(obs)

    def merge_pooling_params(self, params: PoolingParams | None = None) -> PoolingParams:
        extra = dict(params.extra_kwargs or {}) if params is not None else {}
        if self._pending_extra:
            extra.update(self._pending_extra)
            self._pending_extra = None
        return PoolingParams(task=POOLING_TASK, extra_kwargs=extra or None)

    def post_process(
        self, model_output: Sequence[PoolingRequestOutput], request_id: str | None = None, **kwargs
    ) -> dict:
        obs = self._observations.pop(request_id, None) if self.codec.delta_action_dims else None
        actions = [self.codec.actions(out.outputs.data.float().cpu().numpy(), obs) for out in model_output]
        if len(actions) != 1:
            raise ValueError(f"pi05_droid expects one output per request, got {len(actions)}")
        return {"actions": actions[0].tolist()}
