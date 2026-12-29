"""GPU-accelerated image resize-with-pad preprocessing for the standalone edge runtime (zero vLLM dependency).

On Jetson ARM cores, PIL bilinear resize of two 720p/1080p camera frames takes 4-10 ms and contends with the GPU on
unified LPDDR5X. `resize_with_pad_gpu` performs the same aspect-preserving bilinear resize + black letterbox pad on
the GPU while taking a zero-copy fast path when images already arrive at 224x224 uint8.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from pi05_vllm.openpi_compat import IMAGE_SIZE, image_to_uint8


def resize_with_pad_gpu(
    image: torch.Tensor | np.ndarray,
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """One image [H, W, 3] (or [3, H, W]) uint8/float -> [height, width, 3] uint8 on `device`."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim not in (2, 3) or 0 in arr.shape:
            raise ValueError(f"observation image must be non-empty 2D/3D, got shape {arr.shape}")
        if np.issubdtype(arr.dtype, np.floating):
            if not np.isfinite(arr).all():
                raise ValueError("non-finite values in observation image")
            arr = np.clip(255 * arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            raise ValueError(f"expected uint8 or floating image, got {arr.dtype}")
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] not in (3, 4):
            raise ValueError(f"observation image must have 1, 3, or 4 channels, got shape {arr.shape}")
        arr = np.ascontiguousarray(arr[..., :3])
        if arr.shape[:2] == (height, width) and arr.dtype == np.uint8:
            return torch.from_numpy(arr).to(device=device, non_blocking=True)
        t = torch.from_numpy(arr).to(device=device, non_blocking=True)
    else:
        if image.ndim not in (2, 3) or 0 in image.shape:
            raise ValueError(f"observation image must be non-empty 2D/3D, got shape {tuple(image.shape)}")
        t = image.to(device=device, non_blocking=True)
        if t.is_floating_point():
            if not bool(torch.isfinite(t).all()):
                raise ValueError("non-finite values in observation image")
            t = (255.0 * t).clamp(0.0, 255.0).to(torch.uint8)
        elif t.dtype != torch.uint8:
            raise ValueError(f"expected uint8 or floating image tensor, got {t.dtype}")
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
            t = t.permute(1, 2, 0).contiguous()
        if t.ndim == 2:
            t = t.unsqueeze(-1).expand(-1, -1, 3)
        elif t.shape[-1] == 1:
            t = t.expand(-1, -1, 3)
        elif t.shape[-1] not in (3, 4):
            raise ValueError(f"observation image must have 1, 3, or 4 channels, got shape {tuple(t.shape)}")
        t = t[..., :3]
        if t.shape[:2] == (height, width) and t.dtype == torch.uint8:
            return t.contiguous()

    cur_h, cur_w = int(t.shape[0]), int(t.shape[1])
    ratio = max(cur_w / width, cur_h / height)
    new_h = max(1, int(cur_h / ratio))
    new_w = max(1, int(cur_w / ratio))
    # Match PIL bilinear resize (antialias=True matches Pillow's area/triangle filter for downsampling).
    x = t.permute(2, 0, 1).unsqueeze(0).float()
    resized = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    resized = resized.clamp(0.0, 255.0).round().to(torch.uint8).squeeze(0).permute(1, 2, 0)
    out = torch.zeros(height, width, 3, dtype=torch.uint8, device=t.device)
    pad_h = max(0, (height - new_h) // 2)
    pad_w = max(0, (width - new_w) // 2)
    out[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
    return out


def prepare_images_u8(
    images,
    size: int = IMAGE_SIZE,
    *,
    gpu_resize: bool = False,
    device: torch.device | str = "cuda",
) -> list[np.ndarray] | torch.Tensor:
    """Convert raw camera images to [N, size, size, 3] uint8.
    When every input is already [size, size, 3] uint8 contiguous (openpi client / SHM), returns a zero-copy list of
    numpy arrays for direct staging into pinned memory; otherwise resizes on GPU if `gpu_resize=True` or via PIL."""
    if all(isinstance(im, np.ndarray) and im.dtype == np.uint8 and im.shape == (size, size, 3)
           and im.flags.c_contiguous for im in images):
        return list(images)
    if gpu_resize and torch.cuda.is_available():
        return torch.stack([resize_with_pad_gpu(im, size, size, device=device) for im in images], dim=0)
    return [image_to_uint8(im, size) for im in images]
