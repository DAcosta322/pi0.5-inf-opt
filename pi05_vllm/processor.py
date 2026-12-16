"""vLLM multimodal processor for pi0.5.

Prompt layout (openpi embed_prefix after dropping masked tokens):
    [256 x <image> (camera 0)] [256 x <image> (camera 1)] [BOS, "Task: ..., State: ...;\\nAction: "]
The text part arrives already tokenized (the IOProcessor builds it). This processor only
turns images into pixel_values and inserts the placeholder tokens at the start.

No HF processor is involved. Pixel preprocessing is openpi's resize_with_pad (PIL bilinear, zero
padding) to 224x224 uint8 on the CPU; the model maps uint8 -> [-1, 1] on the GPU with openpi's exact
fp32 formula (x / 255 * 2 - 1), so only 150 KB of uint8 per camera crosses the process boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from transformers import BatchFeature

from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptIndexTargets,
    PromptInsertion,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.renderers import TokenizeParams

from pi05_vllm.config import Pi05Config
from pi05_vllm.openpi_compat import image_to_uint8


def images_to_uint8(images: Sequence[object], size: int) -> torch.Tensor:
    """openpi image path for a list of images (PIL or HWC/CHW uint8/float arrays) -> [N, size, size, 3] uint8."""
    out = []
    for im in images:
        arr = image_to_uint8(im, size)
        out.append(torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)))  # may be read-only (frombuffer)
    return torch.stack(out)


class Pi05ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> Pi05Config:
        return self.ctx.get_hf_config(Pi05Config)

    def get_default_tok_params(self) -> TokenizeParams:
        # The IOProcessor tokenizes itself (BOS included); never add special tokens again.
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": self.get_hf_config().num_images}

    def get_num_image_tokens(self) -> int:
        return self.get_hf_config().num_image_tokens

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        return {"image": self.get_num_image_tokens()}


class Pi05DummyInputsBuilder(BaseDummyInputsBuilder[Pi05ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        size = self.info.get_hf_config().vision_config.image_size
        return {
            "image": self._get_dummy_images(
                width=size,
                height=size,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }


class Pi05MultiModalProcessor(BaseMultiModalProcessor[Pi05ProcessingInfo]):
    def _call_hf_processor(self, hf_data: Mapping[str, object], hf_kwargs: Mapping[str, object]) -> BatchFeature:
        images = hf_data.get("images") or []
        if not isinstance(images, (list, tuple)):
            images = [images]
        size = self.info.get_hf_config().vision_config.image_size
        return BatchFeature({"pixel_values": images_to_uint8(images, size)})

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(pixel_values=MultiModalFieldConfig.batched("image"))

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        image_token_id = self.info.get_hf_config().image_token_index
        num_tokens = self.info.get_num_image_tokens()
        # All camera placeholders go before the text, in item order (base, left wrist).
        return [
            PromptInsertion(
                modality="image",
                target=PromptIndexTargets.start(),
                insertion=PromptUpdateDetails.select_token_id(
                    [image_token_id] * num_tokens, embed_token_id=image_token_id
                ),
            )
        ]
