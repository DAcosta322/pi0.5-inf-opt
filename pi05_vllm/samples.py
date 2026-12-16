"""Deterministic DROID-format observations for parity tests and benchmarks (numpy + PIL only, so the
openpi environment can import it too)."""

from __future__ import annotations

import pathlib

import numpy as np
from PIL import Image, ImageDraw

PROMPTS = (
    "pick up the red cup and put it in the bowl",
    "put the marker in the pot",
    "close the top drawer",
    "wipe the table with the towel",
)


def _scene(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """Smooth background + a few colored shapes: closer to camera statistics than white noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = rng.uniform(40, 200, 3)
    grad = rng.uniform(-60, 60, (2, 3))
    img = base + (yy / height)[..., None] * grad[0] + (xx / width)[..., None] * grad[1]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(3, 7))):
        x0, y0 = int(rng.integers(0, width - 20)), int(rng.integers(0, height - 20))
        x1, y1 = x0 + int(rng.integers(10, width // 3)), y0 + int(rng.integers(10, height // 3))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        (draw.ellipse if rng.random() < 0.5 else draw.rectangle)([x0, y0, x1, y1], fill=color)
    arr = np.asarray(im).astype(np.int16) + rng.integers(-6, 7, (height, width, 3))  # sensor noise
    return np.clip(arr, 0, 255).astype(np.uint8)


def _photo_crops(rng: np.random.Generator, height: int, width: int) -> tuple[np.ndarray, np.ndarray] | None:
    root = pathlib.Path(__file__).resolve().parents[1] / "third_party" / "libero" / "images" / "fig1.png"
    if not root.exists():
        return None
    im = np.asarray(Image.open(root).convert("RGB"))
    out = []
    for _ in range(2):
        y = int(rng.integers(0, max(1, im.shape[0] - height)))
        x = int(rng.integers(0, max(1, im.shape[1] - width)))
        crop = im[y : y + height, x : x + width]
        out.append(np.asarray(Image.fromarray(crop).resize((width, height), Image.BILINEAR)))
    return out[0], out[1]


def droid_observation(index: int) -> dict:
    """Observation `index` (DROID wire format, 180x320 like DROID's ZED cameras unless noted)."""
    rng = np.random.default_rng(1000 + index)
    kind = index % 4
    if kind == 1:  # white-noise images, already 224x224 (no resize)
        ext = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        wrist = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    elif kind == 2 and (crops := _photo_crops(rng, 180, 320)) is not None:
        ext, wrist = crops
    else:
        ext, wrist = _scene(rng, 180, 320), _scene(rng, 180, 320)
    return {
        "observation/exterior_image_1_left": ext,
        "observation/wrist_image_left": wrist,
        "observation/joint_position": rng.uniform(-1.5, 1.5, 7),
        "observation/gripper_position": rng.uniform(0.0, 1.0, 1),
        "prompt": PROMPTS[index % len(PROMPTS)],
    }


LIBERO_PROMPTS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "put both the alphabet soup and the tomato sauce in the basket",
    "open the middle drawer of the cabinet",
    "turn on the stove and put the moka pot on it",
)


def libero_observation(index: int) -> dict:
    """Observation `index` in the LIBERO wire format (224x224 uint8 images, as openpi's LIBERO client sends them)."""
    rng = np.random.default_rng(2000 + index)
    return {
        "observation/image": _scene(rng, 224, 224),
        "observation/wrist_image": _scene(rng, 224, 224),
        "observation/state": rng.uniform(-1.0, 1.0, 8),
        "prompt": LIBERO_PROMPTS[index % len(LIBERO_PROMPTS)],
    }


def sample_observation(observation_format: str, index: int) -> dict:
    """A client-side observation in the checkpoint's wire format (warm-up, smoke tests)."""
    if observation_format == "libero":
        return libero_observation(index)
    return client_side(droid_observation(index))


def noise(index: int, horizon: int = 15, action_dim: int = 32) -> np.ndarray:
    return np.random.default_rng(5000 + index).standard_normal((horizon, action_dim)).astype(np.float32)


def client_side(obs: dict, size: int = 224) -> dict:
    """What openpi's DROID client does before sending (examples/droid/main.py): resize_with_pad to 224x224."""
    from pi05_vllm.openpi_compat import resize_with_pad

    out = dict(obs)
    for key in ("observation/exterior_image_1_left", "observation/wrist_image_left"):
        out[key] = resize_with_pad(np.asarray(obs[key]), size, size)
    return out


def droid_frames(path: str | None = None) -> list[dict]:
    """Real DROID-100 frames (scripts/fetch_droid_frames.py) as openpi DROID observation dicts (raw 180x320)."""
    import pathlib

    path = path or str(pathlib.Path(__file__).resolve().parents[1] / "data/droid_frames.npz")
    with np.load(path) as z:  # NpzFile decompresses on every z[key]: read each array once
        d = {k: z[k] for k in ("exterior", "wrist", "joint_position", "gripper_position", "prompt")}
    return [
        {
            "observation/exterior_image_1_left": d["exterior"][i],
            "observation/wrist_image_left": d["wrist"][i],
            "observation/joint_position": d["joint_position"][i],
            "observation/gripper_position": d["gripper_position"][i],
            "prompt": str(d["prompt"][i]),
        }
        for i in range(len(d["prompt"]))
    ]


def libero_frames(path: str | None = None, trials: tuple[int, int] | None = None) -> list[dict]:
    """Recorded LIBERO observations (bench/libero/libero_eval.py --record-every, merged by scripts/libero_frames.py) as
    the openpi LIBERO client sends them (224x224 images); trials: keep trials in [first, last) only (calibration and
    screening frames come from different trials)."""
    import pathlib

    path = path or str(pathlib.Path(__file__).resolve().parents[1] / "data/libero_frames.npz")
    with np.load(path) as z:
        d = {k: z[k] for k in ("image", "wrist", "state", "prompt", "trial")}
    keep = range(len(d["prompt"])) if trials is None else np.flatnonzero(
        (d["trial"] >= trials[0]) & (d["trial"] < trials[1]))
    return [
        {
            "observation/image": d["image"][i],
            "observation/wrist_image": d["wrist"][i],
            "observation/state": d["state"][i],
            "prompt": str(d["prompt"][i]),
        }
        for i in keep
    ]


def gate_noise(frame: int, seed: int, horizon: int = 15, action_dim: int = 32) -> np.ndarray:
    return np.random.default_rng(10_000 + 100 * frame + seed).standard_normal((horizon, action_dim)).astype(np.float32)
