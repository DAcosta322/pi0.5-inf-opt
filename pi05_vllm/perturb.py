"""Image perturbations for the R1 gate and quantisation calibration (deterministic per seed).

Applied to the raw camera frames (DROID: 180x320 uint8) before the client's resize_with_pad, i.e. where real camera
changes happen, so the letterbox padding added afterwards stays exact zeros. Magnitudes are fixed in advance and
moderate (an exposure change, a soft focus, sensor noise, a small camera shift, heavy JPEG): the gate asks whether
a lever keeps the policy's response to such inputs, not whether the policy itself is robust to them.

  brightness  intensity x 0.75 or x 1.25
  contrast    (x - mean) x 0.7 or x 1.3 + mean
  blur        Gaussian blur, radius 1.2 px
  noise       additive Gaussian noise, std 6 intensity levels
  crop        random 88% x 88% window (same aspect), resized back to the full frame
  jpeg        JPEG round trip at quality 35

Scene changes (2026-12-19), kept apart in SCENE_KINDS so that KINDS, and every gate result built on it, stay as they were:
  paste       a crop of another episode's frame (a third of the height, a quarter of the width) pasted at a random place into one camera
              chosen at random (paste_observation; the same camera of the other frame): something appears, as sharp as the rest
"""

from __future__ import annotations

import io

import numpy as np

KINDS = ("brightness", "contrast", "blur", "noise", "crop", "jpeg")
SCENE_KINDS = ("paste",)
CAMERA_KEYS = ("observation/exterior_image_1_left", "observation/wrist_image_left")
LIBERO_CAMERA_KEYS = ("observation/image", "observation/wrist_image")


def perturb_image(image: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """uint8 [H, W, 3] -> uint8 [H, W, 3]."""
    from PIL import Image, ImageFilter

    x = np.asarray(image)
    if x.dtype != np.uint8 or x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"expected uint8 [H, W, 3], got {x.dtype} {x.shape}")
    if kind == "brightness":
        y = x.astype(np.float32) * rng.choice([0.75, 1.25])
    elif kind == "contrast":
        xf = x.astype(np.float32)
        y = (xf - xf.mean()) * rng.choice([0.7, 1.3]) + xf.mean()
    elif kind == "blur":
        return np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(radius=1.2)))
    elif kind == "noise":
        y = x.astype(np.float32) + rng.normal(0.0, 6.0, size=x.shape)
    elif kind == "crop":
        h, w = x.shape[:2]
        ch, cw = round(0.88 * h), round(0.88 * w)
        top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
        crop = Image.fromarray(np.ascontiguousarray(x[top : top + ch, left : left + cw]))
        return np.asarray(crop.resize((w, h), Image.BILINEAR))
    elif kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(x).save(buf, format="JPEG", quality=35)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))
    else:
        raise ValueError(f"unknown perturbation {kind!r} (one of {KINDS})")
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def perturb_observation(obs: dict, kind: str, seed: int, keys: tuple[str, ...] = CAMERA_KEYS) -> dict:
    """The same perturbation kind on every camera (independent random draws per camera)."""
    rng = np.random.default_rng(seed)
    out = dict(obs)
    for key in keys:
        out[key] = perturb_image(obs[key], kind, rng)
    return out


def paste_observation(obs: dict, donor: dict, seed: int, keys: tuple[str, ...] = CAMERA_KEYS) -> dict:
    """SCENE_KINDS' paste: one camera (chosen by seed) gets a crop of the donor's same camera, a third of the height and a quarter of the
    width of the frame, from a random place of the donor to a random place of the frame. The other camera is unchanged."""
    rng = np.random.default_rng(seed)
    key = keys[int(rng.integers(len(keys)))]
    x, d = np.asarray(obs[key]), np.asarray(donor[key])
    if x.dtype != np.uint8 or x.ndim != 3 or d.shape != x.shape:
        raise ValueError(f"paste: frame {x.dtype} {x.shape}, donor {d.shape}")
    h, w = x.shape[:2]
    ch, cw = h // 3, w // 4
    sy, sx = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    ty, tx = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    y = x.copy()
    y[ty : ty + ch, tx : tx + cw] = d[sy : sy + ch, sx : sx + cw]
    return {**obs, key: y}
