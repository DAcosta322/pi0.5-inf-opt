"""Observations for training and screening add-ons: model inputs exactly as the serving codec builds them.

  PromptIds(model_dir)(prompt, state)      -> token ids (openpi PaligemmaTokenizer; state tokens if the config has them)
  DroidTrainFrames(dir, model_dir)         -> data/droid_train/*.npz (scripts/fetch_droid_train.py), JPEG kept
  DroidEvalFrames(npz, model_dir)          -> data/droid101_{dev,test}.npz plus scripts/r1_sample.py's perturbations
  LiberoTrainFrames(dir, model_dir)        -> LIBERO rollouts packed by scripts/libero_train_shards.py (pi05_libero)
  LiberoEvalFrames(npz, model_dir)         -> data/libero_frames.npz (scripts/libero_frames.py)
  train_frames(dir, model_dir), eval_frames(npz, model_dir, clean) pick the class from the files
  collate(items)                           -> images uint8 [B, 2, 224, 224, 3], ids (list of lists), meta

Images follow the openpi DROID client: decode, resize_with_pad to 224x224 (pi05_vllm.openpi_compat), cameras in model
order (exterior, left wrist). No vLLM import: usable from DataLoader workers.
"""

from __future__ import annotations

import glob
import io
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_vllm.openpi_compat import Pi05PromptTokens, load_norm_stats, resize_with_pad  # noqa: E402


class PromptIds:
    def __init__(self, model_dir: str | pathlib.Path):
        import sentencepiece

        d = pathlib.Path(model_dir)
        cfg = json.loads((d / "config.json").read_text())
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(d / "paligemma_tokenizer.model"))
        self.discrete_state = bool(cfg.get("discrete_state_input", True))
        self.stats = load_norm_stats(d / cfg.get("norm_stats_file", "norm_stats.json"))
        self.tok = Pi05PromptTokens(lambda text, bos: self.sp.encode(text, add_bos=bos), cfg.get("max_token_len", 200))

    def __call__(self, prompt: str, state: np.ndarray | None) -> list[int]:
        norm = self.stats["state"].normalize(np.asarray(state, np.float64)) if self.discrete_state else None
        return self.tok(prompt, norm)


def _jpeg(blob: np.ndarray, off: np.ndarray, i: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(blob[off[i]: off[i + 1]].tobytes())).convert("RGB"))


class DroidTrainFrames(torch.utils.data.Dataset):
    """All frames of data/droid_train/*.npz. Item: (images uint8 [2, 224, 224, 3], ids, meta dict)."""

    def __init__(self, root: str | pathlib.Path = ROOT / "data/droid_train",
                 model_dir: str | pathlib.Path = ROOT / "checkpoints/pi05_droid_vllm", shards: list[str] | None = None):
        files = sorted(glob.glob(str(pathlib.Path(root) / "*.npz")))
        files = [f for f in files if not f.endswith(".tmp.npz")]
        if shards is not None:
            files = [f for f in files if pathlib.Path(f).stem in shards]
        if not files:
            raise FileNotFoundError(f"no shards in {root}")
        self.parts = []
        self.index = []  # (part, row)
        for k, f in enumerate(files):
            z = np.load(f)
            part = {key: z[key] for key in z.files}
            self.parts.append(part)
            self.index += [(k, i) for i in range(len(part["prompt"]))]
        self.model_dir = model_dir
        self._ids = None

    def __len__(self) -> int:
        return len(self.index)

    def episode_key(self, n: int) -> str:
        k, i = self.index[n]
        return str(self.parts[k]["source"][i]).split("@")[0]

    def __getitem__(self, n: int):
        if self._ids is None:  # built lazily: one SentencePiece processor per DataLoader worker
            self._ids = PromptIds(self.model_dir)
        k, i = self.index[n]
        p = self.parts[k]
        ext = resize_with_pad(_jpeg(p["ext_jpeg"], p["ext_off"], i))
        wrist = resize_with_pad(_jpeg(p["wrist_jpeg"], p["wrist_off"], i))
        state = np.concatenate([p["joint"][i], p["gripper"][i]])
        ids = self._ids(str(p["prompt"][i]), state)
        return np.stack([ext, wrist]), ids, {"source": str(p["source"][i]), "n": n}


class DroidEvalFrames(torch.utils.data.Dataset):
    """scripts/r1_sample.py's frame set (clean frames, then each perturbation kind) of a droid101 npz."""

    def __init__(self, data: str | pathlib.Path = ROOT / "data/droid101_dev.npz",
                 model_dir: str | pathlib.Path = ROOT / "checkpoints/pi05_droid_vllm", clean: int = 512,
                 per_kind: int = 128):
        from scripts.r1_sample import frame_set

        self.items, _, _ = frame_set(str(data), clean, per_kind)
        self.ids = PromptIds(model_dir)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, n: int):
        obs, kind, frame, episode = self.items[n]
        imgs = np.stack([resize_with_pad(np.asarray(obs["observation/exterior_image_1_left"])),
                         resize_with_pad(np.asarray(obs["observation/wrist_image_left"]))])
        state = np.concatenate([np.asarray(obs["observation/joint_position"], np.float64),
                                np.asarray(obs["observation/gripper_position"], np.float64).reshape(-1)])
        return imgs, self.ids(obs["prompt"], state), {"kind": kind, "frame": frame, "episode": episode, "n": n}


class LiberoTrainFrames(DroidTrainFrames):
    """LIBERO training shards (scripts/libero_train_shards.py): data/droid_train's JPEG layout with the agent view in
    ext_*, images already as the openpi LIBERO client sends them (224x224), the 8-dim eef state (pi05_libero's prompt
    has no state tokens, so PromptIds ignores it)."""

    def __getitem__(self, n: int):
        if self._ids is None:
            self._ids = PromptIds(self.model_dir)
        k, i = self.index[n]
        p = self.parts[k]
        imgs = np.stack([resize_with_pad(_jpeg(p["ext_jpeg"], p["ext_off"], i)),
                         resize_with_pad(_jpeg(p["wrist_jpeg"], p["wrist_off"], i))])
        ids = self._ids(str(p["prompt"][i]), p["state"][i])
        return imgs, ids, {"source": str(p["source"][i]), "n": n}


class LiberoEvalFrames(torch.utils.data.Dataset):
    """The first `clean` frames (all if None) of a scripts/libero_frames.py npz (images as the client sent them)."""

    def __init__(self, data: str | pathlib.Path = ROOT / "data/libero_frames.npz",
                 model_dir: str | pathlib.Path = ROOT / "checkpoints/pi05_libero_vllm", clean: int | None = None):
        z = np.load(data)
        n = len(z["prompt"]) if clean is None else min(clean, len(z["prompt"]))
        pick = np.linspace(0, len(z["prompt"]) - 1, n).round().astype(int)  # spread over the recorded episodes
        self.image, self.wrist = z["image"][pick], z["wrist"][pick]
        self.state, self.prompt, self.episode = z["state"][pick], z["prompt"][pick], z["episode"][pick]
        self.ids = PromptIds(model_dir)

    def __len__(self) -> int:
        return len(self.prompt)

    def __getitem__(self, n: int):
        imgs = np.stack([resize_with_pad(self.image[n]), resize_with_pad(self.wrist[n])])
        return imgs, self.ids(str(self.prompt[n]), self.state[n]), {"kind": None, "episode": int(self.episode[n]),
                                                                   "n": n}


def train_frames(root: str | pathlib.Path, model_dir: str | pathlib.Path):
    """DroidTrainFrames, or LiberoTrainFrames for shards written by scripts/libero_train_shards.py."""
    files = sorted(f for f in glob.glob(str(pathlib.Path(root) / "*.npz")) if not f.endswith(".tmp.npz"))
    if files:
        with np.load(files[0]) as z:
            if "format" in z.files and str(z["format"]) == "libero":
                return LiberoTrainFrames(root, model_dir)
    return DroidTrainFrames(root, model_dir)


def eval_frames(data: str | pathlib.Path, model_dir: str | pathlib.Path, clean: int):
    """Clean evaluation frames: DroidEvalFrames for a droid101 npz, LiberoEvalFrames for a scripts/libero_frames.py
    npz (it has a wrist array)."""
    with np.load(data) as z:
        libero = "wrist" in z.files and "image" in z.files
    if libero:
        return LiberoEvalFrames(data, model_dir, clean)
    return DroidEvalFrames(data, model_dir, clean=clean, per_kind=0)


def collate(items):
    imgs = torch.from_numpy(np.stack([it[0] for it in items]))
    return imgs, [list(it[1]) for it in items], [it[2] for it in items]


def augment_images(imgs: torch.Tensor, p: float, exterior: int = 0) -> torch.Tensor:
    """openpi's training augmentation for pi0.5 (openpi/models/model.py, preprocess_observation with train=True) on a
    random share p of the frames: the exterior camera (index `exterior`; DROID's and LIBERO's first) is cropped to 95%
    at a random position, resized back and rotated by up to 5 degrees (one bilinear warp, zeros outside); every camera
    of the frame gets brightness, contrast and saturation factors in [0.7, 1.3], [0.6, 1.4] and [0.5, 1.5] (openpi's
    ColorJitter(0.3, 0.4, 0.5), torchvision's factor convention). imgs [B, C, H, W, 3] uint8 (any device) -> uint8,
    rounded; the other frames are returned unchanged. Uses the global torch RNG."""
    import math

    import torch.nn.functional as F

    b, c, h, w, _ = imgs.shape
    dev = imgs.device
    idx = (torch.rand(b, device=dev) < p).nonzero().squeeze(1)
    if len(idx) == 0:
        return imgs
    n = len(idx)
    x = imgs[idx].float().div(255.0).permute(0, 1, 4, 2, 3)  # [n, C, 3, H, W]
    s = 0.95  # crop side: the output's normalised coordinates map to s * R(angle) u + offset in the input's
    off = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - s)
    ang = (torch.rand(n, device=dev) * 2 - 1) * math.radians(5.0)
    cos, sin = ang.cos() * s, ang.sin() * s
    theta = torch.stack([torch.stack([cos, -sin, off[:, 0]], -1), torch.stack([sin, cos, off[:, 1]], -1)], 1)
    ext = x[:, exterior]
    grid = F.affine_grid(theta, list(ext.shape), align_corners=False)
    x[:, exterior] = F.grid_sample(ext, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def factor(lo, hi):
        return lo + (hi - lo) * torch.rand(n, c, 1, 1, 1, device=dev)

    def gray(y):
        return (0.299 * y[:, :, 0:1] + 0.587 * y[:, :, 1:2] + 0.114 * y[:, :, 2:3])

    x = (x * factor(0.7, 1.3)).clamp(0, 1)
    m = gray(x).mean(dim=(2, 3, 4), keepdim=True)
    x = ((x - m) * factor(0.6, 1.4) + m).clamp(0, 1)
    g = gray(x)
    x = ((x - g) * factor(0.5, 1.5) + g).clamp(0, 1)
    out = imgs.clone()
    out[idx] = x.mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 1, 3, 4, 2)
    return out


def augment_images_multicam(imgs: torch.Tensor, p: float) -> torch.Tensor:
    """Per-camera content-box spatial + focus + photometric augmentation on uint8 [B, C, H, W, 3].

    Unlike `augment_images` (which only crops camera 0 to 95%), this independently augments EVERY camera
    (both exterior and wrist) inside the active non-letterbox content rows `[r0:r1)` (0..224 on LIBERO,
    49..175 on letterboxed DROID), preserving any black letterbox borders as exact zeros:
      - In-bounds random crop/zoom (p_crop=0.85, scale ~ U(0.84, 1.00), valid in-bounds shift)
      - Separable 5x5 Gaussian focus blur (p_blur=0.35, sigma ~ U(0.8, 1.5))
      - Per-camera brightness/contrast/saturation jitter + additive Gaussian sensor noise (p_noise=0.35)
    """
    import torch.nn.functional as F

    b, c, h, w, _ = imgs.shape
    dev = imgs.device
    idx = (torch.rand(b, device=dev) < p).nonzero().squeeze(1)
    if len(idx) == 0:
        return imgs
    nonblack = (imgs.amax(dim=(0, 1, 3, 4)) > 0).nonzero().squeeze(1)
    r0, r1 = (int(nonblack[0]), int(nonblack[-1]) + 1) if len(nonblack) > 0 else (0, h)
    hc = r1 - r0
    n = len(idx)
    nc = n * c
    x = imgs[idx, :, r0:r1, :, :].float().div(255.0).permute(0, 1, 4, 2, 3).reshape(nc, 3, hc, w)

    # 1. Per-camera in-bounds random crop/zoom (zero out-of-bounds pixels, commutes with resize_with_pad)
    do_crop = torch.rand(nc, device=dev) < 0.85
    s = torch.where(do_crop, 0.84 + 0.16 * torch.rand(nc, device=dev), torch.ones(nc, device=dev))
    max_off = 1.0 - s
    off_x = (torch.rand(nc, device=dev) * 2.0 - 1.0) * max_off
    off_y = (torch.rand(nc, device=dev) * 2.0 - 1.0) * max_off
    theta = torch.zeros(nc, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = s
    theta[:, 1, 1] = s
    theta[:, 0, 2] = off_x
    theta[:, 1, 2] = off_y
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # 2. Per-camera separable 5x5 Gaussian focus blur
    blur_idx = (torch.rand(nc, device=dev) < 0.35).nonzero().squeeze(1)
    if len(blur_idx) > 0:
        sigma = 0.8 + 0.7 * torch.rand(len(blur_idx), 1, device=dev)
        coords = torch.arange(-2, 3, device=dev, dtype=x.dtype).view(1, 5)
        k1 = torch.exp(-0.5 * (coords / sigma).pow(2))
        k1 = k1 / k1.sum(dim=1, keepdim=True)
        # Apply separable horizontal then vertical depthwise conv across selected camera views
        xb = x[blur_idx]  # [m, 3, hc, w]
        m_b = len(blur_idx)
        kh = k1[:, None, None, :].expand(m_b, 3, 1, 5).reshape(m_b * 3, 1, 1, 5)
        kv = k1[:, None, :, None].expand(m_b, 3, 5, 1).reshape(m_b * 3, 1, 5, 1)
        xb_g = xb.reshape(1, m_b * 3, hc, w)
        xb_g = F.conv2d(F.pad(xb_g, (2, 2, 0, 0), mode="reflect"), kh, groups=m_b * 3)
        xb_g = F.conv2d(F.pad(xb_g, (0, 0, 2, 2), mode="reflect"), kv, groups=m_b * 3)
        x[blur_idx] = xb_g.reshape(m_b, 3, hc, w)

    # 3. Per-camera brightness, contrast, saturation, and Gaussian sensor noise
    def factor(lo: float, hi: float) -> torch.Tensor:
        return (lo + (hi - lo) * torch.rand(nc, 1, 1, 1, device=dev)).to(x.dtype)

    def gray(y: torch.Tensor) -> torch.Tensor:
        return 0.299 * y[:, 0:1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:3]

    x = (x * factor(0.75, 1.25)).clamp(0.0, 1.0)
    mean_g = gray(x).mean(dim=(2, 3), keepdim=True)
    x = ((x - mean_g) * factor(0.70, 1.30) + mean_g).clamp(0.0, 1.0)
    g = gray(x)
    x = ((x - g) * factor(0.70, 1.30) + g).clamp(0.0, 1.0)
    do_noise = (torch.rand(nc, 1, 1, 1, device=dev) < 0.35).to(x.dtype)
    std = (2.0 + 5.0 * torch.rand(nc, 1, 1, 1, device=dev)) / 255.0
    x = (x + torch.randn_like(x) * std * do_noise).clamp(0.0, 1.0)

    out = imgs.clone()
    out[idx, :, r0:r1, :, :] = (
        x.mul(255.0).round().clamp(0.0, 255.0).to(torch.uint8).reshape(n, c, 3, hc, w).permute(0, 1, 3, 4, 2)
    )
    return out


def augment_images_r1_perturb(imgs: torch.Tensor, p: float) -> torch.Tensor:
    """GPU batched augmentation aligned with `pi05_vllm/perturb.py`'s 6 R1 perturbation kinds.

    For each selected frame, picks one perturbation kind uniformly across
    `(brightness, contrast, blur, noise, crop, jpeg)` and applies independent per-camera draws inside the active
    non-letterbox content rows `[r0:r1)`, preserving black letterbox bars as exact zeros.
    """
    import torch.nn.functional as F

    b, c, h, w, _ = imgs.shape
    dev = imgs.device
    idx = (torch.rand(b, device=dev) < p).nonzero().squeeze(1)
    if len(idx) == 0:
        return imgs
    nonblack = (imgs.amax(dim=(0, 1, 3, 4)) > 0).nonzero().squeeze(1)
    r0, r1 = (int(nonblack[0]), int(nonblack[-1]) + 1) if len(nonblack) > 0 else (0, h)
    hc = r1 - r0
    n = len(idx)
    x = imgs[idx, :, r0:r1, :, :].float().div(255.0).permute(0, 1, 4, 2, 3)  # [n, c, 3, hc, w]
    kinds = torch.randint(0, 6, (n,), device=dev)

    # 0: brightness (x 0.72..0.82 or 1.18..1.28)
    m0 = (kinds == 0).nonzero().squeeze(1)
    if len(m0) > 0:
        hi = torch.randint(0, 2, (len(m0), c, 1, 1, 1), device=dev).bool()
        fac = torch.where(hi, 1.18 + 0.10 * torch.rand(len(m0), c, 1, 1, 1, device=dev),
                          0.72 + 0.10 * torch.rand(len(m0), c, 1, 1, 1, device=dev))
        x[m0] = (x[m0] * fac).clamp(0.0, 1.0)

    # 1: contrast ((x - mean) * (0.68..0.76 or 1.24..1.34) + mean)
    m1 = (kinds == 1).nonzero().squeeze(1)
    if len(m1) > 0:
        hi = torch.randint(0, 2, (len(m1), c, 1, 1, 1), device=dev).bool()
        fac = torch.where(hi, 1.24 + 0.10 * torch.rand(len(m1), c, 1, 1, 1, device=dev),
                          0.68 + 0.08 * torch.rand(len(m1), c, 1, 1, 1, device=dev))
        mean = x[m1].mean(dim=(2, 3, 4), keepdim=True)
        x[m1] = ((x[m1] - mean) * fac + mean).clamp(0.0, 1.0)

    # 2: Gaussian blur (radius ~1.0..1.4 px)
    m2 = (kinds == 2).nonzero().squeeze(1)
    if len(m2) > 0:
        xb = x[m2].reshape(-1, 3, hc, w)
        nb = xb.shape[0]
        sigma = 1.0 + 0.4 * torch.rand(nb, 1, device=dev)
        coords = torch.arange(-3, 4, device=dev, dtype=x.dtype).view(1, 7)
        k1 = torch.exp(-0.5 * (coords / sigma).pow(2))
        k1 = k1 / k1.sum(dim=1, keepdim=True)
        kh = k1[:, None, None, :].expand(nb, 3, 1, 7).reshape(nb * 3, 1, 1, 7)
        kv = k1[:, None, :, None].expand(nb, 3, 7, 1).reshape(nb * 3, 1, 7, 1)
        xg = xb.reshape(1, nb * 3, hc, w)
        xg = F.conv2d(F.pad(xg, (3, 3, 0, 0), mode="reflect"), kh, groups=nb * 3)
        xg = F.conv2d(F.pad(xg, (0, 0, 3, 3), mode="reflect"), kv, groups=nb * 3)
        x[m2] = xg.reshape(len(m2), c, 3, hc, w).clamp(0.0, 1.0)

    # 3: additive Gaussian sensor noise (std 4..8 / 255)
    m3 = (kinds == 3).nonzero().squeeze(1)
    if len(m3) > 0:
        std = (4.0 + 4.0 * torch.rand(len(m3), c, 1, 1, 1, device=dev)) / 255.0
        x[m3] = (x[m3] + torch.randn_like(x[m3]) * std).clamp(0.0, 1.0)

    # 4: aspect-preserving 86-92% content-box crop
    m4 = (kinds == 4).nonzero().squeeze(1)
    if len(m4) > 0:
        xc = x[m4].reshape(-1, 3, hc, w)
        nc = xc.shape[0]
        s = 0.86 + 0.06 * torch.rand(nc, device=dev)
        max_off = 1.0 - s
        theta = torch.zeros(nc, 2, 3, device=dev, dtype=x.dtype)
        theta[:, 0, 0] = s
        theta[:, 1, 1] = s
        theta[:, 0, 2] = (torch.rand(nc, device=dev) * 2.0 - 1.0) * max_off
        theta[:, 1, 2] = (torch.rand(nc, device=dev) * 2.0 - 1.0) * max_off
        grid = F.affine_grid(theta, list(xc.shape), align_corners=False)
        x[m4] = F.grid_sample(xc, grid, mode="bilinear", padding_mode="border", align_corners=False).reshape(
            len(m4), c, 3, hc, w
        )

    # 5: GPU JPEG quality ~35 proxy (4:2:0 chroma subsampling + 8x8 block high-frequency damping & quantization)
    m5 = (kinds == 5).nonzero().squeeze(1)
    if len(m5) > 0:
        xj = x[m5].reshape(-1, 3, hc, w)
        r_c, g_c, b_c = xj[:, 0:1], xj[:, 1:2], xj[:, 2:3]
        y_l = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
        cb = -0.168736 * r_c - 0.331264 * g_c + 0.5 * b_c
        cr = 0.5 * r_c - 0.418688 * g_c - 0.081312 * b_c
        # 4:2:0 chroma subsampling + coarse quantization
        c_lo = F.interpolate(torch.cat([cb, cr], dim=1), scale_factor=0.5, mode="area")
        c_q = (c_lo * 20.0).round() / 20.0
        c_up = F.interpolate(c_q, size=(hc, w), mode="bilinear", align_corners=False)
        # 8x8 block luma smoothing + coarse step quantization
        bh, bw = max(1, hc // 8), max(1, w // 8)
        y_blk = F.interpolate(F.adaptive_avg_pool2d(y_l, (bh, bw)), size=(hc, w), mode="nearest")
        y_detail = ((y_l - y_blk) * 14.0).round() / 14.0
        y_q = (y_blk + 0.72 * y_detail).clamp(0.0, 1.0)
        cb_u, cr_u = c_up[:, 0:1], c_up[:, 1:2]
        r_o = (y_q + 1.402 * cr_u).clamp(0.0, 1.0)
        g_o = (y_q - 0.344136 * cb_u - 0.714136 * cr_u).clamp(0.0, 1.0)
        b_o = (y_q + 1.772 * cb_u).clamp(0.0, 1.0)
        x[m5] = torch.cat([r_o, g_o, b_o], dim=1).reshape(len(m5), c, 3, hc, w)

    out = imgs.clone()
    out[idx, :, r0:r1, :, :] = (
        x.mul(255.0).round().clamp(0.0, 255.0).to(torch.uint8).permute(0, 1, 3, 4, 2)
    )
    return out
