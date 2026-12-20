"""IOProcessor plugin `pi05_droid`: openpi DROID observations in, unnormalized DROID actions out.
(LIBERO checkpoints, config observation_format="libero": libero_policy observations in, [H, 7] actions out.)

Model-independent pre/post-processing lives in `pi05_vllm/codec.py` (zero vLLM dependency) and is re-exported here
for backwards compatibility.
"""

from __future__ import annotations

import collections
import contextvars
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vllm.config import VllmConfig
from vllm.inputs import PromptType
from vllm.outputs import PoolingRequestOutput
from vllm.plugins.io_processors.interface import IOProcessor
from vllm.pooling_params import PoolingParams

from pi05_vllm.codec import TOKENIZER_FILE, Pi05DroidCodec, Pi05Tokenizer, decode_arrays
from pi05_vllm.openpi_compat import DroidObservation
from pi05_vllm.pooler import POOLING_TASK

__all__ = ["TOKENIZER_FILE", "Pi05Tokenizer", "Pi05DroidCodec", "Pi05DroidIOProcessor", "decode_arrays",
           "io_processor_qualname"]

MAX_PENDING_OBSERVATIONS = 64  # bounds memory if a client aborts mid-flight before post_process() runs


def io_processor_qualname() -> str:
    return "pi05_vllm.io_processor.Pi05DroidIOProcessor"


class Pi05DroidIOProcessor(IOProcessor[dict, dict]):
    def __init__(self, vllm_config: VllmConfig, renderer):
        super().__init__(vllm_config, renderer)
        model_config = vllm_config.model_config
        self.codec = Pi05DroidCodec(model_config.model, model_config.hf_config)
        # Task-local contextvar isolates concurrent async HTTP requests between pre_process and merge_pooling_params.
        self._pending_extra: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
            f"pi05_pending_extra_{id(self)}", default=None
        )
        # Bounded FIFO map so aborted/errored requests cannot leak raw RGB frames on delta-action checkpoints.
        self._observations: collections.OrderedDict[str | None, DroidObservation] = collections.OrderedDict()

    def parse_data(self, data: object) -> dict:
        if not isinstance(data, Mapping):
            raise ValueError("pi05_droid expects an openpi DROID observation dict")
        return dict(data)

    def pre_process(self, prompt: dict, request_id: str | None = None, **kwargs) -> PromptType | Sequence[PromptType]:
        # Clear any stale task-local extra from an earlier failed pre_process call.
        self._pending_extra.set(None)
        prompt = decode_arrays(prompt)
        obs = self.codec.observation(prompt)
        out = self.codec.prompt(obs)
        extra: dict[str, Any] = {}
        if prompt.get("noise") is not None:
            extra["noise"] = np.asarray(prompt["noise"], dtype=np.float32).tolist()
        if prompt.get("seed") is not None:
            extra["seed"] = int(prompt["seed"])
        self._pending_extra.set(extra or None)
        if self.codec.delta_action_dims:
            self._observations[request_id] = obs
            self._observations.move_to_end(request_id)
            while len(self._observations) > MAX_PENDING_OBSERVATIONS:
                self._observations.popitem(last=False)
        return out

    def merge_pooling_params(self, params: PoolingParams | None = None) -> PoolingParams:
        extra = dict(params.extra_kwargs or {}) if params is not None else {}
        pending = self._pending_extra.get()
        if pending:
            extra.update(pending)
            self._pending_extra.set(None)
        return PoolingParams(task=POOLING_TASK, extra_kwargs=extra or None)

    def post_process(
        self, model_output: Sequence[PoolingRequestOutput], request_id: str | None = None, **kwargs
    ) -> dict:
        obs = self._observations.pop(request_id, None) if self.codec.delta_action_dims else None
        actions = [self.codec.actions(out.outputs.data.float().cpu().numpy(), obs) for out in model_output]
        if len(actions) != 1:
            raise ValueError(f"pi05_droid expects one output per request, got {len(actions)}")
        return {"actions": actions[0].tolist()}
