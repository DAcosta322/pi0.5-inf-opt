"""Pi05ForActionPrediction: pi0.5 (openpi) as a vLLM pooling model.

forward()  = SigLIP image tokens + text embeddings -> Gemma-2B prefix, which leaves its per-layer
             post-RoPE K/V in a dense stash (prefix.py);
pooler()   = the 10-step flow-matching loop of the action expert over that stash (pooler.py),
             returning [action_horizon, action_dim] fp32 actions (normalized space).
The IOProcessor plugin (io_processor.py) turns robot observations into prompts and the pooled
output into robot actions.
"""

from __future__ import annotations

import os
from collections.abc import Hashable, Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsQuant,
)
from vllm.model_executor.models.interfaces_base import attn_type, default_pooling_type
from vllm.model_executor.models.siglip import SiglipVisionModel
from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from pi05_vllm.config import Pi05Config
from pi05_vllm.expert import Pi05ActionExpert
from pi05_vllm.ops.rope_stash import STASH_BLOCK, register_stash
from pi05_vllm.pooler import Pi05ActionPooler
from pi05_vllm.prefix import Pi05PrefixModel
from pi05_vllm.processor import Pi05DummyInputsBuilder, Pi05MultiModalProcessor, Pi05ProcessingInfo

logger = init_logger("vllm.pi05." + __name__.rsplit(".", 1)[-1])

_STACKED = (
    # (param suffix, checkpoint suffix, shard id)
    (".qkv_proj.", ".q_proj.", "q"),
    (".qkv_proj.", ".k_proj.", "k"),
    (".qkv_proj.", ".v_proj.", "v"),
    (".gate_up_proj.", ".gate_proj.", 0),
    (".gate_up_proj.", ".up_proj.", 1),
)


class Pi05SiglipEmbeddings(nn.Module):
    """SigLIP patch + position embedding in fp32, as openpi does ("do patch extraction and posemb in
    float32"), then cast to the model dtype. Same parameter names as vLLM's SiglipVisionEmbeddings."""

    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.patch_embedding = nn.Conv2d(config.num_channels, config.hidden_size, config.patch_size, config.patch_size)
        num_patches = (config.image_size // config.patch_size) ** 2
        self.position_embedding = nn.Embedding(num_patches, config.hidden_size)

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        dtype = self.patch_embedding.weight.dtype
        x = F.conv2d(
            pixel_values.float(),
            self.patch_embedding.weight.float(),
            self.patch_embedding.bias.float(),
            stride=self.patch_size,
        )
        x = x.flatten(2).transpose(1, 2) + self.position_embedding.weight.float()
        return x.to(dtype)


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


@attn_type("encoder_only")
@default_pooling_type(seq_pooling_type="LAST", tok_pooling_type="ALL")
@MULTIMODAL_REGISTRY.register_processor(
    Pi05MultiModalProcessor, info=Pi05ProcessingInfo, dummy_inputs=Pi05DummyInputsBuilder
)
class Pi05ForActionPrediction(nn.Module, SupportsMultiModal, SupportsEncoderCudaGraph, SupportsQuant):
    is_pooling_model = True
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return None  # placeholders are inserted by the processor, not by a chat template
        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: Pi05Config = vllm_config.model_config.hf_config
        self.config = config
        sched = vllm_config.scheduler_config
        if sched.max_num_seqs != 1:
            raise ValueError("pi05 keeps one request's prefix K/V in a dense stash; run with --max-num-seqs 1")
        text = config.text_config
        max_tokens = max(sched.max_num_batched_tokens, vllm_config.model_config.max_model_len)
        # Prefix slots [0, P) + suffix slots [P, P + H); the profiling dummy run uses P = max_num_batched_tokens.
        self.num_slots = _round_up(max_tokens + config.action_horizon, STASH_BLOCK)
        # The key is a constant inside the compiled prefix graph, and vLLM caches compiled graphs across
        # processes, so it must not depend on the process (an id()-based key broke cached artifacts).
        # One live model per key and process: a newer instance re-registers (and takes over) it. A second engine beside
        # the first needs its own key (PI05_STASH_KEY) and must run eager, so that no compiled graph with that key
        # reaches the cache (pi05_vllm/difference.py make_lanes).
        self.stash_key = os.environ.get("PI05_STASH_KEY", "pi05")
        # Not a registered buffer: nothing in vLLM should move or snapshot it.
        self.kv_stash = torch.zeros(text.num_hidden_layers, self.num_slots, 2 * text.head_dim)
        register_stash(self.stash_key, self.kv_stash)

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_tower = SiglipVisionModel(
                config.vision_config, quant_config=None, prefix=maybe_prefix(prefix, "vision_tower")
            )
            self.vision_tower.vision_model.embeddings = Pi05SiglipEmbeddings(config.vision_config)
            self.multi_modal_projector = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=True)
        with self._mark_language_model(vllm_config):
            # quant_config (FP8 tier) reaches only the prefix linears.
            self.prefix_lm = Pi05PrefixModel(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "prefix_lm"),
                stash_key=self.stash_key,
                max_positions=self.num_slots,
            )
        self.expert = Pi05ActionExpert(config, stash_key=self.stash_key, num_slots=self.num_slots)
        self._share_rope_tables()
        self.pooler = Pi05ActionPooler(self.expert, num_slots=self.num_slots)
        self.configure_mm_token_handling(config.vocab_size, [config.image_token_index])
        logger.info("pi05: K/V stash %s slots x %d layers", self.num_slots, text.num_hidden_layers)

    def _share_rope_tables(self) -> None:
        self.expert.rope_cos = self.prefix_lm.rope_cos
        self.expert.rope_sin = self.prefix_lm.rope_sin

    # ------------------------------------------------------------------ inputs
    def get_language_model(self) -> nn.Module:
        return self.prefix_lm

    def _encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """uint8 [N, H, W, 3] -> [N, 256, 2048] image tokens (not scaled)."""
        device = self.multi_modal_projector.weight.device
        # [-1, 1] fp32 NCHW, op for op as openpi (x.astype(f32) / 255.0 * 2.0 - 1.0).
        x = pixel_values.to(device=device, non_blocking=True).permute(0, 3, 1, 2).float()
        x = x / 255.0 * 2.0 - 1.0
        feats = self.vision_tower(x)  # [N, 256, 1152], post_layernorm applied
        return self.multi_modal_projector(feats)

    @staticmethod
    def _pixel_values(mm_kwargs: dict[str, Any]) -> torch.Tensor:
        pv = mm_kwargs["pixel_values"]
        return torch.stack(list(pv)) if isinstance(pv, (list, tuple)) else pv

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        if kwargs.get("pixel_values") is None:
            return []
        return self._encode_images(self._pixel_values(kwargs))

    # --- SupportsEncoderCudaGraph: SigLIP + projector replayed as one graph per image count --------
    # (enabled with compilation_config {"cudagraph_mm_encoder": true}; ignored under enforce_eager)

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        return EncoderCudaGraphConfig(
            modalities=["image"], buffer_keys=["pixel_values"], out_hidden_size=self.config.projection_dim
        )

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        n = self.config.num_image_tokens
        return n, n * self.config.num_images  # one graph per image count (1 and 2)

    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, Any]):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        n = self.config.num_image_tokens
        return [EncoderItemSpec(input_size=n, output_tokens=n) for _ in range(len(self._pixel_values(mm_kwargs)))]

    def select_encoder_cudagraph_items(self, mm_kwargs: dict[str, Any], indices: list[int]) -> dict[str, Any]:
        pv = self._pixel_values(mm_kwargs)
        if list(indices) == list(range(len(pv))):
            return {"pixel_values": pv}
        return {"pixel_values": pv[list(indices)]}

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphCaptureInputs

        num = max(1, min(token_budget // self.config.num_image_tokens, max_batch_size))
        size = self.config.vision_config.image_size
        return EncoderCudaGraphCaptureInputs({"pixel_values": torch.zeros(num, size, size, 3, dtype=torch.uint8, device=device)})

    def prepare_encoder_cudagraph_replay_buffers(
        self, mm_kwargs: dict[str, Any], max_batch_size: int, max_frames_per_batch: int, path: str = "default"
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphReplayBuffers

        return EncoderCudaGraphReplayBuffers(values={"pixel_values": self._pixel_values(mm_kwargs)})

    def encoder_cudagraph_forward(self, values: dict[str, torch.Tensor], path: str = "default") -> torch.Tensor:
        return self._encode_images(values["pixel_values"]).flatten(0, 1)

    def encoder_eager_forward(self, mm_kwargs: dict[str, Any], path: str = "default") -> torch.Tensor:
        return self._encode_images(self._pixel_values(mm_kwargs)).flatten(0, 1)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise RuntimeError("pipeline parallelism is not supported")
        return self.prefix_lm(input_ids, positions, None, inputs_embeds)

    # ------------------------------------------------------------------ weights
    def _skip(self, name: str) -> bool:
        last = self.config.text_config.num_hidden_layers - 1
        if name == "prefix_lm.norm.weight":  # prefix output is never used
            return True
        if name.startswith(f"prefix_lm.layers.{last}."):  # last prefix layer: only norm + QKV are needed
            rest = name[len(f"prefix_lm.layers.{last}.") :]
            return not (rest.startswith("input_layernorm.") or rest.startswith("self_attn.q_proj.")
                        or rest.startswith("self_attn.k_proj.") or rest.startswith("self_attn.v_proj."))
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        vision: list[tuple[str, torch.Tensor]] = []
        skipped = 0
        vt = "vision_tower.vision_model."
        for name, weight in weights:
            if name.startswith(vt):
                vision.append((name[len(vt) :], weight))
                continue
            if self._skip(name):
                skipped += 1
                continue
            for param_suffix, ckpt_suffix, shard in _STACKED:
                if ckpt_suffix in name:
                    pname = name.replace(ckpt_suffix, param_suffix)
                    param = params[pname]
                    param.weight_loader(param, weight, shard)
                    loaded.add(pname)
                    break
            else:
                if name not in params:
                    raise KeyError(f"unexpected checkpoint tensor {name!r}")
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)
        loaded |= {vt + n for n in self.vision_tower.vision_model.load_weights(vision)}
        missing = set(params) - loaded
        if missing:
            raise ValueError(f"pi05: parameters missing from the checkpoint: {sorted(missing)[:10]} ...")
        self.expert.build_ada_table()
        if self.expert.fused_epilogues or self.expert.splitk_rope:  # before any CUDA-graph capture of the expert
            self.expert.refresh_fused_weights()
        register_stash(self.stash_key, self.kv_stash)
        self._share_rope_tables()
        logger.info("pi05: loaded %d tensors (%d intentionally skipped); adaRMS table built", len(loaded), skipped)
        return loaded
