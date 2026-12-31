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


def normalize_raw_image_u8(image: torch.Tensor | np.ndarray) -> np.ndarray | torch.Tensor:
    """Validate and normalize one observation image to contiguous `[H, W, 3]` uint8 without host/device migration.

    CPU numpy arrays stay on CPU (avoiding unpinned synchronous `cudaMemcpy` stalls so `EdgeEngine` can copy them
    into pinned staging memory); CUDA tensors stay on CUDA.
    """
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
        return np.ascontiguousarray(arr[..., :3])

    if image.ndim not in (2, 3) or 0 in image.shape:
        raise ValueError(f"observation image must be non-empty 2D/3D, got shape {tuple(image.shape)}")
    t = image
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
    t = t[..., :3].contiguous()
    return t if t.is_cuda else np.ascontiguousarray(t.numpy())


class GpuImageResizer:
    """Pinned-staging, CUDA-graph-captured batched 2-camera resize-with-pad straight into `EdgeEngine.pixels`.

    Eliminates per-camera unpinned synchronous `cudaMemcpy` stalls, eager `F.interpolate` launches, and extra
    device-to-device staging copies while remaining bit-identical to `resize_with_pad_gpu`.
    """

    def __init__(
        self,
        num_images: int,
        in_h: int,
        in_w: int,
        out_size: int,
        pixels_dst: torch.Tensor,
        *,
        pool=None,
    ):
        if in_h <= 0 or in_w <= 0 or out_size <= 0:
            raise ValueError(f"invalid resize dimensions: ({in_h}, {in_w}) -> {out_size}")
        self.num_images = int(num_images)
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.out_size = int(out_size)
        self.device = pixels_dst.device
        self.pixels_dst = pixels_dst

        ratio = max(in_w / out_size, in_h / out_size)
        self.new_h = max(1, int(in_h / ratio))
        self.new_w = max(1, int(in_w / ratio))
        self.pad_h = max(0, (out_size - self.new_h) // 2)
        self.pad_w = max(0, (out_size - self.new_w) // 2)

        self.h_raw = torch.zeros((self.num_images, self.in_h, self.in_w, 3), dtype=torch.uint8, pin_memory=True)
        self.np_raw = self.h_raw.numpy()
        self.d_raw = torch.zeros((self.num_images, self.in_h, self.in_w, 3), dtype=torch.uint8, device=self.device)
        self.graph = self._capture(pool=pool)

    def _run(self) -> None:
        x = self.d_raw.permute(0, 3, 1, 2).float()
        r = F.interpolate(x, size=(self.new_h, self.new_w), mode="bilinear", align_corners=False, antialias=True)
        r = r.clamp(0.0, 255.0).round().to(torch.uint8).permute(0, 2, 3, 1)
        self.pixels_dst.zero_()
        self.pixels_dst[:, self.pad_h : self.pad_h + self.new_h, self.pad_w : self.pad_w + self.new_w].copy_(r)

    def _capture(self, *, pool=None) -> torch.cuda.CUDAGraph:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        ctx = (
            torch.cuda.graph(g, pool=pool, capture_error_mode="thread_local")
            if pool is not None
            else torch.cuda.graph(g, capture_error_mode="thread_local")
        )
        with ctx:
            self._run()
        torch.cuda.synchronize(self.device)
        return g

    def stage_and_replay(self, images_u8) -> None:
        """Copy CPU uint8 frames into pinned memory, async H2D, and replay the captured resize graph."""
        for k in range(self.num_images):
            np.copyto(self.np_raw[k], images_u8[k], casting="no")
        self.d_raw.copy_(self.h_raw, non_blocking=True)
        self.graph.replay()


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


def prepare_raw_images_for_engine(
    images,
    size: int = IMAGE_SIZE,
    *,
    gpu_resize: bool = True,
    device: torch.device | str = "cuda",
) -> list[np.ndarray] | torch.Tensor:
    """Zero-stall image preparation for `EdgePolicy.infer()` -> `EdgeEngine.infer()`.

    When `gpu_resize=True` and every camera frame arrives as a CPU array with the same `(H, W, 3)` shape (e.g.,
    `256x256` LIBERO or `180x320` DROID), returns contiguous CPU uint8 arrays directly so `EdgeEngine` stages them
    into pinned memory and resizes in-graph via `GpuImageResizer` with zero synchronous H2D stalls.
    Falls back to `prepare_images_u8` for mixed camera resolutions or CUDA-resident tensors.
    """
    if not gpu_resize or not torch.cuda.is_available():
        return prepare_images_u8(images, size, gpu_resize=False, device=device)
    normed = [normalize_raw_image_u8(im) for im in images]
    if all(isinstance(im, np.ndarray) for im in normed):
        shapes = {im.shape for im in normed}
        if len(shapes) == 1:
            return normed
    return torch.stack([resize_with_pad_gpu(im, size, size, device=device) for im in normed], dim=0)
