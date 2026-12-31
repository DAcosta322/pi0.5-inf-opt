"""Image-token selection after SigLIP (Phase 3 of the plan): which encoded patches enter the Gemma prefix.

Selectors (LossyConfig.tokens), all with per-camera quotas (exterior share S percent, default 50) and the kept tokens'
original RoPE positions:
  stride:N[:S]    static: a near-uniform sub-grid of each camera's encoded rows (no per-call work);
  pool2           static: 2x2 average pooling of each camera's patch grid (a quarter of the tokens; each pooled token
                  takes the position of its top-left patch);
  coverage:N[:S]  per call: greedy facility location on each camera's tokens with similarity
                  relu(cos(f_i, f_j)) * exp(-|p_i - p_j|^2 / (2 sigma^2)) (sigma in patches): every token is
                  "covered" by its most similar kept token, and each greedy step keeps the token with the largest
                  coverage gain. Runs on the GPU inside the CUDA graph (no host syncs; a fused kernel comes only if
                  it wins the R1 ranking).
Training-free selectors from the papers (#47, #53, #54); random:N and camera0 stay in the fast lane as anchors.
"""

from __future__ import annotations

import math
import re

import torch

SPEC = re.compile(r"(stride|coverage):(\d+)(?::(\d+))?|pool2|asym192|hier128")
COVERAGE_SIGMA = 2.0


def parse(tokens: str) -> tuple[str, int | None, int]:
    """(kind, N, exterior percent) for a selector spec; N is None for pool2 / asym192 / hier128."""
    m = SPEC.fullmatch(tokens)
    if m is None:
        raise ValueError(f"not a selector spec: {tokens!r}")
    if tokens == "pool2":
        return "pool2", None, 50
    if tokens == "asym192":
        return "asym192", None, 33
    if tokens == "hier128":
        return "hier128", None, 50
    share = int(m.group(3)) if m.group(3) else 50
    if not 0 <= share <= 100:
        raise ValueError(f"{tokens}: exterior share must be a percentage")
    return m.group(1), int(m.group(2)), share


def quotas(n: int, share: int, num_cameras: int, per_camera: int) -> list[int]:
    """Tokens per camera: camera 0 (exterior) gets share percent of n, the wrist cameras split the rest."""
    if num_cameras == 1:
        q = [n]
    else:
        ext = round(n * share / 100)
        rest = n - ext
        q = [ext] + [rest // (num_cameras - 1) + (1 if c < rest % (num_cameras - 1) else 0)
                     for c in range(num_cameras - 1)]
    if any(x > per_camera or x < 0 for x in q):
        raise ValueError(f"quotas {q} exceed {per_camera} tokens per camera")
    return q


def stride_indices(rows: int, cols: int, k: int) -> list[int]:
    """k patch indices (row-major in a rows x cols grid) spread near-uniformly: a sub-grid with the grid's aspect
    ratio, then evenly spaced extra or dropped cells to hit exactly k."""
    if k <= 0:
        return []
    if k >= rows * cols:
        return list(range(rows * cols))
    r = max(1, min(rows, round(math.sqrt(k * rows / cols))))
    c = max(1, min(cols, math.ceil(k / r)))
    while r * c < k:
        r = min(rows, r + 1)
        c = max(1, min(cols, math.ceil(k / r)))
    rr = [round((i + 0.5) * rows / r - 0.5) for i in range(r)]
    cc = [round((j + 0.5) * cols / c - 0.5) for j in range(c)]
    cells = [y * cols + x for y in rr for x in cc]
    if len(cells) > k:  # drop evenly spaced cells
        keep = [round(i * (len(cells) - 1) / (k - 1)) for i in range(k)] if k > 1 else [len(cells) // 2]
        cells = [cells[i] for i in keep]
    return sorted(cells)


def static_selection(kind: str, n: int | None, share: int, num_cameras: int, rows: int, cols: int) -> list[int]:
    """Global indices into the [num_cameras * rows * cols] encoded tokens for stride (pool2: top-left patches)."""
    per = rows * cols
    if kind == "pool2":
        return [c * per + y * cols + x for c in range(num_cameras) for y in range(0, rows - 1, 2)
                for x in range(0, cols - 1, 2)]
    if kind != "stride":
        raise ValueError(f"{kind} is not a static selector")
    out = []
    for c, q in enumerate(quotas(n, share, num_cameras, per)):
        out += [c * per + i for i in stride_indices(rows, cols, q)]
    return out


def pool2(feats: torch.Tensor, num_cameras: int, rows: int, cols: int) -> torch.Tensor:
    """[num_cameras * rows * cols, d] -> [num_cameras * (rows // 2) * (cols // 2), d], 2x2 means (odd edges dropped),
    in the order of static_selection("pool2")."""
    d = feats.shape[-1]
    x = feats.view(num_cameras, rows, cols, d)[:, : rows // 2 * 2, : cols // 2 * 2]
    x = x.reshape(num_cameras, rows // 2, 2, cols // 2, 2, d).float().mean(dim=(2, 4))
    return x.reshape(-1, d).to(feats.dtype)


def asym192_pool(feats: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """Asymmetric 2-camera spatial pooling: exterior camera 0 uses 2x2 mean (64 tokens on 16x16), wrist camera 1 uses
    1x2 horizontal-pair mean (128 tokens on 16x16) -> 192 total image tokens.

    Supports both flat `[2 * grid * grid, d]` (EdgeEngine) and batched `[B, 2, grid * grid, d]` (Pi05Torch) tensors.
    """
    if grid % 2:
        raise ValueError(f"asym192_pool requires an even grid, got grid={grid}")
    per = grid * grid
    d = feats.shape[-1]
    if feats.dim() == 2:
        if feats.shape[0] != 2 * per:
            raise ValueError(f"asym192_pool expected {2 * per} rows for grid={grid}, got {feats.shape[0]}")
        c0 = feats[:per].view(grid // 2, 2, grid // 2, 2, d).float().mean(dim=(1, 3)).reshape(-1, d)
        c1 = feats[per:].view(grid, grid // 2, 2, d).float().mean(dim=2).reshape(-1, d)
        return torch.cat([c0, c1], dim=0).to(feats.dtype)
    if feats.dim() == 4 and feats.shape[1] == 2 and feats.shape[2] == per:
        b = feats.shape[0]
        c0 = feats[:, 0].view(b, grid // 2, 2, grid // 2, 2, d).float().mean(dim=(2, 4)).reshape(b, -1, d)
        c1 = feats[:, 1].view(b, grid, grid // 2, 2, d).float().mean(dim=3).reshape(b, -1, d)
        return torch.cat([c0, c1], dim=1).to(feats.dtype)
    raise ValueError(f"asym192_pool expected [2*{per}, d] or [B, 2, {per}, d], got {tuple(feats.shape)}")


def hier128_wrist_pool(feats: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """Stage-2 vertical 2x1 wrist pooling for `tokens=hier128` (`16x8 -> 8x8 = 64` wrist tokens).

    Accepts:
      - `[3*q, d]` (EdgeEngine flat `[64 ext | 128 wrist]`) -> `[2*q, d]` (`[64 ext | 64 wrist]`),
      - `[B, 3*q, d]` (batched `[64 ext | 128 wrist]`) -> `[B, 2*q, d]`,
      - `[B, 2*q, d]` (Pi05Torch wrist-only `[B, 128, d]`) -> `[B, q, d]`.
    """
    if grid % 2:
        raise ValueError(f"hier128_wrist_pool requires an even grid, got grid={grid}")
    q = (grid // 2) * (grid // 2)
    d = feats.shape[-1]
    if feats.dim() == 2 and feats.shape[0] == 3 * q:
        c0 = feats[:q]
        c1 = feats[q:].view(grid // 2, 2, grid // 2, d).float().mean(dim=1).reshape(q, d).to(feats.dtype)
        return torch.cat([c0, c1], dim=0)
    if feats.dim() == 3 and feats.shape[1] == 3 * q:
        b = feats.shape[0]
        c0 = feats[:, :q]
        c1 = feats[:, q:].view(b, grid // 2, 2, grid // 2, d).float().mean(dim=2).reshape(b, q, d).to(feats.dtype)
        return torch.cat([c0, c1], dim=1)
    if feats.dim() == 3 and feats.shape[1] == 2 * q:
        b = feats.shape[0]
        return feats.view(b, grid // 2, 2, grid // 2, d).float().mean(dim=2).reshape(b, q, d).to(feats.dtype)
    raise ValueError(f"hier128_wrist_pool expected [3*{q}, d], [B, 3*{q}, d], or [B, 2*{q}, d], got {tuple(feats.shape)}")


def merged_image_positions(tokens_mode: str, num_cameras: int = 2, grid: int = 16) -> list[int]:
    """Original patch RoPE positions for pooled image tokens (`pool2`, `asym192`, or `hier128`)."""
    if grid % 2:
        raise ValueError(f"merged_image_positions requires an even grid, got grid={grid}")
    per = grid * grid
    if tokens_mode == "pool2":
        return [c * per + y * grid + x for c in range(num_cameras) for y in range(0, grid, 2) for x in range(0, grid, 2)]
    if tokens_mode == "hier128":
        if num_cameras != 2:
            raise ValueError(f"hier128 requires 2 cameras, got num_cameras={num_cameras}")
        return [c * per + y * grid + x for c in range(num_cameras) for y in range(0, grid, 2) for x in range(0, grid, 2)]
    if tokens_mode == "asym192":
        if num_cameras != 2:
            raise ValueError(f"asym192 requires 2 cameras, got num_cameras={num_cameras}")
        c0 = [y * grid + x for y in range(0, grid, 2) for x in range(0, grid, 2)]
        c1 = [per + y * grid + x for y in range(grid) for x in range(0, grid, 2)]
        return c0 + c1
    raise ValueError(f"unsupported merged tokens_mode: {tokens_mode!r}")


def merged_key_bias_tiers(
    tokens_mode: str, num_cameras: int = 2, grid: int = 16
) -> tuple[tuple[int, float], tuple[int, float]]:
    """Two-tier proportional attention key bias specification `((n1, bias1), (n2, bias2))` in natural log units.

    Keys `[0, n1)` receive `+bias1`; keys `[n1, n2)` receive `+bias2` (when `n2 > 0`).
    """
    from pi05_vllm.lossy import PROP_BIAS, PROP_BIAS_2

    if grid % 2:
        raise ValueError(f"merged_key_bias_tiers requires an even grid, got grid={grid}")
    q = (grid // 2) * (grid // 2)
    if tokens_mode == "pool2":
        return (num_cameras * q, PROP_BIAS), (0, 0.0)
    if tokens_mode == "hier128":
        if num_cameras != 2:
            raise ValueError(f"hier128 requires 2 cameras, got num_cameras={num_cameras}")
        return (num_cameras * q, PROP_BIAS), (0, 0.0)
    if tokens_mode == "asym192":
        if num_cameras != 2:
            raise ValueError(f"asym192 requires 2 cameras, got num_cameras={num_cameras}")
        return (q, PROP_BIAS), (q + grid * (grid // 2), PROP_BIAS_2)
    raise ValueError(f"unsupported merged tokens_mode: {tokens_mode!r}")


def spatial_kernel(rows: int, cols: int, sigma: float, device=None) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(rows, dtype=torch.float32), torch.arange(cols, dtype=torch.float32),
                          indexing="ij")
    p = torch.stack([y.reshape(-1), x.reshape(-1)], dim=1)
    d2 = torch.cdist(p, p).pow(2)
    return torch.exp(-d2 / (2 * sigma * sigma)).to(device)


def spatial_kernel_at(rc: torch.Tensor, sigma: float) -> torch.Tensor:
    """Kernel of the patches at (row, col) coordinates rc [..., n, 2] (any float dtype): [..., n, n] fp32."""
    rc = rc.float()
    d2 = (rc[..., :, None, :] - rc[..., None, :, :]).pow(2).sum(-1)
    return torch.exp(-d2 / (2 * sigma * sigma))


def patch_contrast_topk(pixels: torch.Tensor, rows: tuple[int, int], patch: int, k: int) -> torch.Tensor:
    """Per camera, the k patches of rows [r0, r1) with the largest luma standard deviation, as sorted indices into
    the (r1 - r0) x grid content patches: pixels [cams, H, W, 3] uint8 -> [cams, k] int64. Device ops only."""
    r0, r1 = rows
    x = pixels[:, r0 * patch : r1 * patch].float()
    y = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114  # [cams, rows * patch, W]
    cams, hh, ww = y.shape
    y = y.view(cams, hh // patch, patch, ww // patch, patch).permute(0, 1, 3, 2, 4).reshape(cams, -1, patch * patch)
    score = y.var(dim=-1, unbiased=False)  # [cams, rows * grid]
    return score.topk(k, dim=1).indices.sort(dim=1).values


def coverage_greedy(sim: torch.Tensor, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """Greedy facility location: k row indices of sim [n, n] (sim >= 0), sorted. Device ops only (graph-capturable)."""
    n = sim.shape[0]
    cur = torch.zeros(n, dtype=sim.dtype, device=sim.device)
    chosen = torch.zeros(n, dtype=torch.bool, device=sim.device)
    idx = torch.empty(k, dtype=torch.long, device=sim.device) if out is None else out
    for t in range(k):
        gain = (sim - cur[None, :]).clamp_(min=0).sum(dim=1).masked_fill_(chosen, -1.0)
        i = gain.argmax().view(1)
        idx[t : t + 1].copy_(i)
        chosen.index_fill_(0, i, True)
        cur = torch.maximum(cur, sim.index_select(0, i).squeeze(0))
    return idx.sort().values


def coverage_select(feats: torch.Tensor, num_cameras: int, per_camera: int, q: list[int], kernel: torch.Tensor,
                    ) -> torch.Tensor:
    """Global sorted indices (sum q) into feats [num_cameras * per_camera, d]; kernel [per_camera, per_camera], or
    one per camera [num_cameras, per_camera, per_camera] (patches selected per call)."""
    parts = []
    for c, k in enumerate(q):
        if k == 0:
            continue
        f = torch.nn.functional.normalize(feats[c * per_camera : (c + 1) * per_camera].float(), dim=-1)
        sim = (f @ f.T).clamp_(min=0) * (kernel[c] if kernel.dim() == 3 else kernel)
        parts.append(coverage_greedy(sim, k) + c * per_camera)
    return torch.cat(parts)
