"""Dependency-free ports of the openpi pieces the server-side pipeline needs.

Everything here mirrors openpi (github.com/Physical-Intelligence/openpi) exactly,
so the vLLM path sees bit-identical inputs to the reference policy:

* prompt format + state discretization  <- src/openpi/models/tokenizer.py (PaligemmaTokenizer, pi05 branch)
* quantile (un)normalization            <- src/openpi/transforms.py (Normalize/Unnormalize, use_quantiles=True)
* resize_with_pad (PIL)                 <- packages/openpi-client/src/openpi_client/image_tools.py
* uint8 -> [-1, 1]                      <- src/openpi/models/model.py (Observation.from_dict)
* DROID input/output mapping            <- src/openpi/policies/droid_policy.py
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Mapping

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
NUM_STATE_BINS = 256
MAX_TOKEN_LEN = 200  # pi05: Pi0Config.max_token_len


# ----------------------------------------------------------------------------- prompt


def clean_prompt(prompt: str) -> str:
    return prompt.strip().replace("_", " ").replace("\n", " ")


def predict_state(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """The robot state one step ahead from the last two (raw units, gripper last): the last motion continued, the gripper kept
    within its range. On DROID 0.25 state bins off on average, against 0.94 for the last state itself (REPORT.md)."""
    s = 2.0 * np.asarray(s1, np.float64) - np.asarray(s2, np.float64)
    s[..., -1] = np.clip(s[..., -1], 0.0, 1.0)
    return s


def discretize_state(state: np.ndarray) -> np.ndarray:
    """openpi: np.digitize(state, bins=linspace(-1, 1, 257)[:-1]) - 1 (no clipping, like openpi)."""
    return np.digitize(state, bins=np.linspace(-1, 1, NUM_STATE_BINS + 1)[:-1]) - 1


def pi05_prompt(prompt: str, normalized_state: np.ndarray | None) -> str:
    """The pi05 text prompt. With `normalized_state=None` this is the pi0 format, which the
    caller must tokenize as tokens(prompt) + tokens("\\n") (see `pi05_prompt_token_ids`)."""
    cleaned = clean_prompt(prompt)
    if normalized_state is None:
        return cleaned
    state_str = " ".join(map(str, discretize_state(np.asarray(normalized_state))))
    return f"Task: {cleaned}, State: {state_str};\nAction: "


def pi05_prompt_token_ids(encode, prompt: str, normalized_state: np.ndarray | None,
                          max_len: int = MAX_TOKEN_LEN) -> list[int]:
    """Token ids exactly as PaligemmaTokenizer.tokenize produces them, minus padding.

    `encode(text, add_bos) -> list[int]` must be the PaliGemma SentencePiece encoder.
    openpi pads to `max_len` with masked tokens; masked tokens neither attend nor take
    positions (positions = cumsum(mask) - 1), so dropping the padding is exact.
    """
    if normalized_state is not None:
        tokens = encode(pi05_prompt(prompt, normalized_state), True)
    else:
        tokens = encode(clean_prompt(prompt), True) + encode("\n", False)
    return list(tokens[:max_len])


class Pi05PromptTokens:
    """pi05_prompt_token_ids without running SentencePiece on every call (~2 us instead of ~18 us).

    The PaliGemma vocabulary splits digits into single-digit pieces, so a pi05 prompt tokenizes as
        tokens("[BOS]Task: <task>, State:") + tokens(" <v>") per state value + tokens(";\\nAction: ").
    The head is cached per task string; the token lists of the 257 possible values (discretize_state yields -1..255,
    it does not clip) and the tail are fixed. verify() compares the composition with the full encoder for every
    value at the first, a middle and the last position and for random states; if any comparison fails, every call
    uses the full encoder instead (self.ok is False).
    """

    VALUES = range(-1, NUM_STATE_BINS)

    def __init__(self, encode, max_len: int = MAX_TOKEN_LEN, num_state: int = 8, cache_size: int = 256):
        self.encode = encode
        self.max_len = max_len
        self.cache_size = cache_size
        ref = list(encode("State:", False))
        self.value_tokens: dict[int, list[int] | None] = {}
        for v in self.VALUES:
            ids = list(encode(f"State: {v}", False))
            self.value_tokens[v] = ids[len(ref):] if ids[: len(ref)] == ref else None
        self.tail = list(encode(";\nAction: ", False))
        self.heads: dict[str, list[int]] = {}
        self.ok = all(t is not None for t in self.value_tokens.values()) and self.verify(num_state)
        self.heads.clear()

    def _head(self, prompt: str) -> list[int]:
        head = self.heads.get(prompt)
        if head is None:
            head = list(self.encode(f"Task: {clean_prompt(prompt)}, State:", True))
            if len(self.heads) >= self.cache_size:
                self.heads.pop(next(iter(self.heads)))
            self.heads[prompt] = head
        return head

    def compose(self, prompt: str, values: list[int]) -> list[int]:
        ids = list(self._head(prompt))
        for v in values:
            ids += self.value_tokens[v]
        ids += self.tail
        return ids[: self.max_len]

    def reference(self, prompt: str, values: list[int]) -> list[int]:
        text = f"Task: {clean_prompt(prompt)}, State: {' '.join(map(str, values))};\nAction: "
        return list(self.encode(text, True)[: self.max_len])

    def verify(self, num_state: int = 8, prompts: list[str] | None = None, random_states: int = 300,
               seed: int = 0) -> bool:
        prompts = prompts or ["Put the marker in the cup", "", "open_the drawer\nnow", " wipe   the table. ", "go " * 120]
        rng = np.random.default_rng(seed)
        for p in prompts:
            for pos in sorted({0, num_state // 2, num_state - 1}):
                fill = rng.integers(-1, NUM_STATE_BINS, num_state).tolist()
                for v in self.VALUES:
                    values = list(fill)
                    values[pos] = v
                    if self.compose(p, values) != self.reference(p, values):
                        return False
            for _ in range(random_states):
                values = rng.integers(-1, NUM_STATE_BINS, num_state).tolist()
                if self.compose(p, values) != self.reference(p, values):
                    return False
        return True

    def __call__(self, prompt: str, normalized_state: np.ndarray | None) -> list[int]:
        if normalized_state is None or not self.ok:
            return pi05_prompt_token_ids(self.encode, prompt, normalized_state, self.max_len)
        return self.compose(prompt, discretize_state(np.asarray(normalized_state)).tolist())


# ----------------------------------------------------------------------------- normalization


@dataclasses.dataclass(frozen=True)
class QuantileStats:
    q01: np.ndarray
    q99: np.ndarray

    def normalize(self, x: np.ndarray) -> np.ndarray:
        q01, q99 = self.q01[..., : x.shape[-1]], self.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        q01, q99 = self.q01, self.q99
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


def load_norm_stats(path: str | pathlib.Path) -> dict[str, QuantileStats]:
    """Reads openpi's norm_stats.json ({"norm_stats": {"state": {...}, "actions": {...}}})."""
    raw = json.loads(pathlib.Path(path).read_text())
    raw = raw.get("norm_stats", raw)
    return {
        key: QuantileStats(q01=np.asarray(v["q01"]), q99=np.asarray(v["q99"]))
        for key, v in raw.items()
    }


# ----------------------------------------------------------------------------- images


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)
    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    return zero_image


def resize_with_pad(images: np.ndarray, height: int = IMAGE_SIZE, width: int = IMAGE_SIZE,
                    method: int = Image.BILINEAR) -> np.ndarray:
    """openpi_client.image_tools.resize_with_pad: [..., H, W, C] uint8 -> [..., height, width, C]."""
    if images.shape[-3:-1] == (height, width):
        return images
    original_shape = images.shape
    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([np.asarray(_resize_with_pad_pil(Image.fromarray(im), height, width, method)) for im in images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def to_uint8_hwc(image) -> np.ndarray:
    """droid_policy._parse_image: float [0,1] -> uint8, CHW -> HWC."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    return image


def image_to_uint8(image, size: int = IMAGE_SIZE) -> np.ndarray:
    """The server-side image path for one image (PIL or HWC/CHW uint8/float array) -> [size, size, 3] uint8.
    Returns the input itself when it is already a contiguous size x size x 3 uint8 array (the openpi client's case)."""
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):  # droid_policy._parse_image
        arr = (255 * arr).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return resize_with_pad(np.ascontiguousarray(arr[..., :3]), size, size)


def uint8_to_model_range(image_u8: np.ndarray) -> np.ndarray:
    """Observation.from_dict: uint8 -> float32 in [-1, 1]."""
    return image_u8.astype(np.float32) / 255.0 * 2.0 - 1.0


# ----------------------------------------------------------------------------- DROID


DROID_IMAGE_KEYS = ("observation/exterior_image_1_left", "observation/wrist_image_left")
DROID_ACTION_DIM = 8


@dataclasses.dataclass
class DroidObservation:
    """One DROID observation in the openpi wire format (droid_policy.make_droid_example)."""

    exterior_image: np.ndarray  # uint8 HWC
    wrist_image: np.ndarray  # uint8 HWC
    joint_position: np.ndarray  # (7,)
    gripper_position: np.ndarray  # (1,)
    prompt: str

    @classmethod
    def from_openpi_dict(cls, obs: Mapping) -> "DroidObservation":
        gripper = np.asarray(obs["observation/gripper_position"], dtype=np.float64)
        if gripper.ndim == 0:
            gripper = gripper[None]
        prompt = obs.get("prompt", "")
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")
        return cls(
            exterior_image=to_uint8_hwc(obs["observation/exterior_image_1_left"]),
            wrist_image=to_uint8_hwc(obs["observation/wrist_image_left"]),
            joint_position=np.asarray(obs["observation/joint_position"], dtype=np.float64),
            gripper_position=gripper,
            prompt=str(prompt),
        )

    def state(self) -> np.ndarray:
        return np.concatenate([self.joint_position, self.gripper_position])

    def images(self) -> list[np.ndarray]:
        """Model image order (base_0_rgb, left_wrist_0_rgb); the masked right wrist is dropped."""
        return [resize_with_pad(self.exterior_image), resize_with_pad(self.wrist_image)]


# ----------------------------------------------------------------------------- LIBERO


LIBERO_IMAGE_KEYS = ("observation/image", "observation/wrist_image")
LIBERO_ACTION_DIM = 7


@dataclasses.dataclass
class LiberoObservation:
    """One LIBERO observation in the openpi wire format (examples/libero/main.py sends both cameras rotated by 180
    degrees and resize_with_pad'ed to 224x224, the 8-dim eef state, and the task). libero_policy.LiberoInputs maps
    them to base_0_rgb and left_wrist_0_rgb and masks the zero right wrist (dropped here, exact). pi05_libero has
    discrete_state_input=False, so its prompt carries no state and the state does not reach the model."""

    image: np.ndarray  # uint8 HWC
    wrist_image: np.ndarray  # uint8 HWC
    state_vec: np.ndarray  # (8,)
    prompt: str

    @classmethod
    def from_openpi_dict(cls, obs: Mapping) -> "LiberoObservation":
        prompt = obs.get("prompt", "")
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")
        state = obs.get("observation/state")
        return cls(
            image=to_uint8_hwc(obs["observation/image"]),
            wrist_image=to_uint8_hwc(obs["observation/wrist_image"]),
            state_vec=np.zeros(8) if state is None else np.asarray(state, dtype=np.float64).reshape(-1),
            prompt=str(prompt),
        )

    def state(self) -> np.ndarray:
        return self.state_vec

    def images(self) -> list[np.ndarray]:
        """Model image order (base_0_rgb, left_wrist_0_rgb)."""
        return [resize_with_pad(self.image), resize_with_pad(self.wrist_image)]


OBSERVATION_FORMATS = {"droid": DroidObservation, "libero": LiberoObservation}
