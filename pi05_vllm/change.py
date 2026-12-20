"""How much the newest frame differs from the one before, in about 0.2 ms on the CPU, while the GPU already works on the
call (2026-12-17).

The prepared policy (pi05_vllm/prepared.py) corrects a prefix computed on the frame 1/15 s earlier, and is wrong when the images
change suddenly (exposure, focus, a bumped camera). One number per camera finds those: the mean absolute Laplacian of the image,
compared with the earlier frame's (bench/fallback_probe.py). It does not see a change that keeps the image as sharp as
before, such as an object that jumps; those go through the network like any other motion.

Since 2026-12-19 content_rows() and sharpness() run as Numba loops in integers: the same numbers in about a quarter of the time
(42 against 162 us for two cameras), so the derivative policy decides an image-change fallback before it launches its call
(pi05_vllm/derivative_lane.py). The NumPy originals (*_reference) define them, and serve where Numba is missing; tests/test_cpu.py
checks that the two agree exactly. Every partial sum is an integer below 2**53, so both means are exact sums divided by the same count.
"""

from __future__ import annotations

import numpy as np

try:
    import numba
except ImportError:  # the NumPy originals then serve
    numba = None


def content_rows_reference(image_u8: np.ndarray) -> tuple[int, int]:
    """[first, last) pixel rows that are not letterbox padding (black), from every 8th column."""
    rows = np.flatnonzero(image_u8[:, ::8].any(axis=(1, 2)))
    return (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, image_u8.shape[0])


def sharpness_reference(images_u8, rows: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Mean absolute Laplacian of R + 2G + B per camera, [cams], over the content rows (NumPy; the definition)."""
    out = np.empty(len(images_u8))
    for c, x in enumerate(images_u8):
        lo, hi = content_rows_reference(x) if rows is None else rows[c]
        x = x[lo:hi].astype(np.int16)
        g = x[..., 0] + 2 * x[..., 1] + x[..., 2]
        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        out[c] = np.abs(lap).mean(dtype=np.float64) if lap.size else 0.0
    return out


if numba is not None:
    @numba.njit(cache=True)  # keeps the GIL: a 42 us loop that released it lost it to other threads for up to the switch interval
    def _rows(x):
        h, w = x.shape[0], x.shape[1]
        lo = -1
        for i in range(h):
            for j in range(0, w, 8):
                if x[i, j, 0] != 0 or x[i, j, 1] != 0 or x[i, j, 2] != 0:
                    lo = i
                    break
            if lo >= 0:
                break
        if lo < 0:
            return 0, h
        for i in range(h - 1, lo - 1, -1):
            for j in range(0, w, 8):
                if x[i, j, 0] != 0 or x[i, j, 1] != 0 or x[i, j, 2] != 0:
                    return lo, i + 1
        return lo, lo + 1

    @numba.njit(cache=True)  # keeps the GIL: a 42 us loop that released it lost it to other threads for up to the switch interval
    def _laplacian_l1(x, lo, hi, g):
        """Sum over the inner pixels of rows [lo, hi) of |4 g - its 4 neighbours|, g = R + 2G + B (g: an int32 buffer [hi - lo, W])."""
        w = x.shape[1]
        for i in range(lo, hi):
            for j in range(w):
                g[i - lo, j] = np.int32(x[i, j, 0]) + np.int32(2) * np.int32(x[i, j, 1]) + np.int32(x[i, j, 2])
        total = np.int64(0)
        for i in range(1, hi - lo - 1):
            acc = np.int32(0)  # one row: at most 222 x 4080 < 2**31
            for j in range(1, w - 1):
                v = np.int32(4) * g[i, j] - g[i - 1, j] - g[i + 1, j] - g[i, j - 1] - g[i, j + 1]
                acc += abs(v)
            total += acc
        return total


def _fast(x) -> bool:
    return (numba is not None and isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.ndim == 3 and x.shape[2] == 3
            and x.shape[1] <= 4096)


def content_rows(image_u8: np.ndarray) -> tuple[int, int]:
    """content_rows_reference()'s rows."""
    if not _fast(image_u8):
        return content_rows_reference(image_u8)
    lo, hi = _rows(image_u8)
    return int(lo), int(hi)


def sharpness(images_u8, rows: list[tuple[int, int]] | None = None) -> np.ndarray:
    """sharpness_reference()'s numbers: the exact integer sum, divided by the count of inner pixels."""
    out = np.empty(len(images_u8))
    for c, x in enumerate(images_u8):
        if not _fast(x):
            out[c] = sharpness_reference([x], None if rows is None else [rows[c]])[0]
            continue
        lo, hi = content_rows(x) if rows is None else rows[c]
        if hi - lo < 3 or x.shape[1] < 3:
            out[c] = 0.0
            continue
        n = (hi - lo - 2) * (x.shape[1] - 2)
        out[c] = float(_laplacian_l1(x, lo, hi, np.empty((hi - lo, x.shape[1]), np.int32))) / float(n)
    return out


def warm() -> None:
    """Compile the Numba loops now (about 0.3 s), not on the first call that counts."""
    x = np.zeros((2, 16, 16, 3), np.uint8)
    x[:, 4:12] = 1
    sharpness(x)
    sharpness(x[:, 2:14])


def change(new: np.ndarray, old: np.ndarray) -> float:
    """The larger camera's |log ratio| of two sharpness() results; a black or flat image counts as sharpness 1."""
    return float(np.abs(np.log(np.maximum(new, 1.0) / np.maximum(old, 1.0))).max())
