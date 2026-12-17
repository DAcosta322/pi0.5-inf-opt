"""How much the newest frame differs from the one before, in about 0.2 ms on the CPU, while the GPU already works on the
call (2026-12-17).

The prepared policy (pi05_vllm/prepared.py) corrects a prefix computed on the frame 1/15 s earlier, and is wrong when the images
change suddenly (exposure, focus, a bumped camera). One number per camera finds those: the mean absolute Laplacian of the image,
compared with the earlier frame's (bench/fallback_probe.py). It does not see a change that keeps the image as sharp as
before, such as an object that jumps; those go through the network like any other motion.
"""

from __future__ import annotations

import numpy as np


def content_rows(image_u8: np.ndarray) -> tuple[int, int]:
    """[first, last) pixel rows that are not letterbox padding (black), from every 8th column."""
    rows = np.flatnonzero(image_u8[:, ::8].any(axis=(1, 2)))
    return (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, image_u8.shape[0])


def sharpness(images_u8, rows: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Mean absolute Laplacian of R + 2G + B per camera, [cams], over the content rows."""
    out = np.empty(len(images_u8))
    for c, x in enumerate(images_u8):
        lo, hi = content_rows(x) if rows is None else rows[c]
        x = x[lo:hi].astype(np.int16)
        g = x[..., 0] + 2 * x[..., 1] + x[..., 2]
        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        out[c] = np.abs(lap).mean(dtype=np.float64) if lap.size else 0.0
    return out


def change(new: np.ndarray, old: np.ndarray) -> float:
    """The larger camera's |log ratio| of two sharpness() results; a black or flat image counts as sharpness 1."""
    return float(np.abs(np.log(np.maximum(new, 1.0) / np.maximum(old, 1.0))).max())
