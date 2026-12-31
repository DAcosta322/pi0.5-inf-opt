"""Trained add-ons for the frozen pi0.5 (the plan's "small distilled add-ons"), shared by the training code
(pi05_train/) and the fast lane's levers head= and compress= (pi05_vllm/lossy.py).

SamplerHead      after the last of K expert passes (K = 1 or 2), maps that pass's final hidden state (the expert's
                 normalised output rows, before action_out_proj), the current sample x and the initial noise eps to a
                 correction of x, so that K passes land where openpi's 10 Euler steps from the same noise land. A
                 per-row MLP plus one transformer block across the H action rows; the last layer starts at zero, so an
                 untrained head is the plain K-pass sampler.
TokenCompressor  per camera, the SigLIP tokens of the kept patch rows (after the projector, 2048-d, as they enter
                 Gemma) -> one token per cell: average pooling plus a learned refinement (zero at init). Cells are
                 pool_h x pool_w everywhere (with 2x2 cells, top-left positions and no attention bias it is a drop-in
                 refinement of the fast lane's tokens=pool2), or a layout c<h>x<w>p<h>x<w> over all 256 patches:
                 h x w cells in the letterbox content rows and in each padding band (fast-lane lever tokens=learned).

Artifacts are training runs: results/train/<name>/head.pt (pi05_train/train_sampler.py) and
results/train/<name>/compressor.pt (pi05_train/train_tokens.py); the levers name the run (head=<name>,
compress=<name>) and the config digest includes the file's hash.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import re

import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "results/train"
FILES = {"head": "head.pt", "compress": "compressor.pt"}
NAME = re.compile(r"[a-z0-9_]+")
LAYOUT = re.compile(r"c(\d+)x(\d+)p(\d+)x(\d+)")


def layout_cells(layout: str, grid: int = 16, content: tuple[int, int] = (3, 13)) -> list[list[int]]:
    """Cells (patch indices within one camera's grid x grid patches) of a layout c<h>x<w>p<h>x<w>: the content rows
    [content[0], content[1]) (the letterbox content of 180x320 frames, pi05_vllm/lossy.py LETTERBOX_ROWS) in h x w
    cells, and each padding band (the rows above and below) in its own cells of the second size; raster order of the
    cells' top-left patches. c1x1 keeps every content token (its cells' means are the tokens themselves)."""
    m = LAYOUT.fullmatch(layout)
    if not m:
        raise ValueError(f"layout must be c<h>x<w>p<h>x<w>, got {layout!r}")
    ch, cw, ph, pw = (int(g) for g in m.groups())
    cells = []
    for r0, r1, h, w in ((0, content[0], ph, pw), (content[0], content[1], ch, cw), (content[1], grid, ph, pw)):
        if h < 1 or w < 1 or (r1 - r0) % h or grid % w:
            raise ValueError(f"layout {layout}: {h}x{w} cells do not tile patch rows [{r0}, {r1}) of a {grid}-wide grid")
        cells += [[(r0 + i * h + a) * grid + j * w + b for a in range(h) for b in range(w)]
                  for i in range((r1 - r0) // h) for j in range(grid // w)]
    return cells


class SamplerHead(nn.Module):
    def __init__(self, width: int = 1024, action_dim: int = 32, horizon: int = 15, hidden: int = 512,
                 mix: bool = True, heads: int = 8, blocks: int = 1):
        super().__init__()
        if blocks < 0 or (blocks > 1 and not mix):
            raise ValueError(f"blocks must be >= 0 (and <= 1 without mix), got {blocks}")
        if blocks > 0 and hidden <= 0:
            raise ValueError(f"hidden must be > 0 when blocks > 0, got hidden={hidden}, blocks={blocks}")
        self.config = dict(width=width, action_dim=action_dim, horizon=horizon, hidden=hidden, mix=mix, heads=heads,
                           blocks=blocks)
        d_in = width + 2 * action_dim
        if blocks == 0 and hidden == 0:
            # Pure linear residual head + per-horizon-step bias (3 tiny CUDA graph nodes, <15 us).
            self.linear = nn.Linear(d_in, action_dim)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            self.h_bias = nn.Parameter(torch.zeros(horizon, action_dim))
            self.inp = None
            self.pos = None
            self.block = None
            self.extra = nn.ModuleList()
            self.out = None
            return

        self.linear = None
        self.h_bias = None
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden))
        self.pos = nn.Parameter(torch.zeros(horizon, hidden))

        def layer():
            return nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout=0.0, activation="gelu",
                                              batch_first=True, norm_first=True)

        self.block = layer() if (mix and blocks >= 1) else None
        self.extra = nn.ModuleList(layer() for _ in range(max(blocks - 1, 0)))  # state-dict compatible for blocks>=1
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, action_dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, hidden: torch.Tensor, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """hidden [..., H, width], x and eps [..., H, A] -> corrected x [..., H, A] (fp32). The parameters' dtype sets
        the compute dtype: fp32 as trained, or bf16 after cast_params_ (lever head_dtype=bf16); x stays fp32 in the sum."""
        if self.linear is not None:
            dt = self.linear.weight.dtype
            z = torch.cat([hidden.to(dt), x.to(dt), eps.to(dt)], dim=-1)
            return x.float() + (self.linear(z) + self.h_bias).float()
        lead = x.shape[:-2]
        dt = self.inp[1].weight.dtype
        z = self.inp(torch.cat([hidden.to(dt), x.to(dt), eps.to(dt)], dim=-1)) + self.pos
        if self.block is not None:
            z = z.reshape(-1, *z.shape[-2:])
            for blk in (self.block, *self.extra):
                z = blk(z)
            z = z.reshape(*lead, *z.shape[-2:])
        return x.float() + self.out(z).float()

    def cast_params_(self, dtype: torch.dtype) -> "SamplerHead":
        """Parameters to dtype in place (the head has no buffers)."""
        for p in self.parameters():
            p.data = p.data.to(dtype)
        return self

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class _XBlock(nn.Module):
    """Pre-LN block for learned queries: cross-attention to the inputs, self-attention among queries, MLP."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.ln_q, self.ln_kv = nn.LayerNorm(width), nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_s = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_m = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        kvn = self.ln_kv(kv)
        q = q + self.cross(self.ln_q(q), kvn, kvn, need_weights=False)[0]
        qs = self.ln_s(q)
        q = q + self.self_attn(qs, qs, qs, need_weights=False)[0]
        return q + self.mlp(self.ln_m(q))


class TokenCompressor(nn.Module):
    """[B, cams, n_in, d_model] SigLIP tokens of patch rows [r0, r1) -> [B, cams * k, d_model], one per cell.

    Base: the mean of each cell (the fast lane's pool2 for 2x2 cells). Refinement: `layers` blocks of cross-attention
    from one query per cell (the projected base plus a learned query embedding) to all of the camera's tokens (plus a
    learned input embedding), then self-attention among the queries; the output projection starts at zero.
    positions: each cell's RoPE position, "topleft" (its top-left patch, as the fast lane's pool2) or "mean";
    size_bias: add log(cell size) to the cells' attention logits (proportional attention; the fast lane has no key
    bias, so lever use needs it off). rows=(3, 13): the letterbox content rows of 180x320 frames. layout: cells from
    layout_cells() over all patch rows (rows must be (0, grid); pool is then unused).
    The parameters' dtype sets the compute dtype (the fast lane casts them to bf16 with cast_params_); the cells'
    means and the output stay fp32.
    """

    def __init__(self, rows: tuple[int, int] = (0, 16), pool: tuple[int, int] = (2, 2), grid: int = 16,
                 cams: int = 2, d_model: int = 2048, width: int = 1024, layers: int = 2, heads: int = 8,
                 positions: str = "topleft", size_bias: bool = False, layout: str | None = None):
        super().__init__()
        if positions not in ("topleft", "mean"):
            raise ValueError(f"positions must be topleft | mean, got {positions!r}")
        self.config = dict(rows=tuple(rows), pool=tuple(pool), grid=grid, cams=cams, d_model=d_model, width=width,
                           layers=layers, heads=heads, positions=positions, size_bias=size_bias, layout=layout)
        r0, r1 = rows
        ph, pw = pool
        nr = r1 - r0
        self.cams, self.n_in = cams, nr * grid
        if layout is not None:
            if tuple(rows) != (0, grid):
                raise ValueError(f"layout {layout} covers all patch rows, got rows {rows}")
            cells = layout_cells(layout, grid)
        else:
            if nr % ph or grid % pw:
                raise ValueError(f"rows {rows} / grid {grid} not divisible by pool {pool}")
            cells = [[(i * ph + a) * grid + j * pw + b for a in range(ph) for b in range(pw)]
                     for i in range(nr // ph) for j in range(grid // pw)]  # raster order, as token_select.pool2
        self.k = len(cells)
        pool_m = torch.zeros(self.k, self.n_in)
        for c, members in enumerate(cells):
            pool_m[c, members] = 1.0 / len(members)
        within = [min(m) if positions == "topleft" else sum(m) / len(m) for m in cells]
        pos = torch.tensor([[256.0 * cam + r0 * grid + w for w in within] for cam in range(cams)])
        self.register_buffer("pool_m", pool_m)
        self.register_buffer("positions", pos.flatten())
        self.register_buffer("bias", torch.tensor([math.log(len(m)) for m in cells] * cams))
        self.register_buffer("patches", torch.arange(r0 * grid, r1 * grid))  # SigLIP input patches per camera
        self.in_norm, self.base_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.in_proj, self.q_proj = nn.Linear(d_model, width), nn.Linear(d_model, width)
        self.in_pos = nn.Parameter(torch.zeros(cams, self.n_in, width))
        self.q_pos = nn.Parameter(torch.zeros(cams, self.k, width))
        self.blocks = nn.ModuleList(_XBlock(width, heads) for _ in range(layers))
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, tok: torch.Tensor):
        """tok [B, cams, n_in, d_model] -> (rows [B, cams * k, d_model] fp32, positions [cams * k] (float),
        bias [cams * k] or None)."""
        b = tok.shape[0]
        dt = self.in_proj.weight.dtype
        base = torch.einsum("kn,bcnd->bckd", self.pool_m, tok.float())  # fp32 cell means
        kv = self.in_proj(self.in_norm(tok.to(dt))) + self.in_pos
        q = self.q_proj(self.base_norm(base.to(dt))) + self.q_pos
        q, kv = q.flatten(0, 1), kv.flatten(0, 1)
        for blk in self.blocks:
            q = blk(q, kv)
        out = base + self.out_proj(self.out_norm(q)).view(b, self.cams, self.k, -1).float()
        return out.flatten(1, 2), self.positions, (self.bias if self.config["size_bias"] else None)

    def cast_params_(self, dtype: torch.dtype) -> "TokenCompressor":
        """Parameters to dtype in place; the buffers (cell means' weights, RoPE positions up to 511, bias) stay fp32."""
        for p in self.parameters():
            p.data = p.data.to(dtype)
        return self

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ----------------------------------------------------------------------------------------------- artifacts
def artifact_path(kind: str, name: str | pathlib.Path) -> pathlib.Path:
    """A run name ([a-z0-9_]+, under results/train) or a path to the file itself."""
    if isinstance(name, str) and NAME.fullmatch(name):
        return ARTIFACT_DIR / name / FILES[kind]
    return pathlib.Path(name)


def artifact_digest(kind: str, name: str | pathlib.Path) -> str:
    path = artifact_path(kind, name)
    if not path.exists():
        raise FileNotFoundError(f"{kind}={name}: no {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _load(kind: str, name, device):
    return torch.load(artifact_path(kind, name), map_location=device, weights_only=True)


def load_head(name, device="cpu"):
    """-> (SamplerHead in eval mode, the K-pass FlowSchedule it was trained on, its initial-noise scale)."""
    from pi05_vllm.sampler import grid

    ck = _load("head", name, device)
    head = SamplerHead(**ck["head_config"]).to(device).eval()
    head.load_state_dict(ck["head"])
    head.requires_grad_(False)
    g = ck["grid"]
    if "noise_scale_vec" in g and g["noise_scale_vec"] is not None:
        head.noise_scale_vec = torch.tensor(g["noise_scale_vec"], dtype=torch.float32, device=device)
    label = f"head_{name}" if isinstance(name, str) and NAME.fullmatch(name) else "head"
    return head, grid(g["times"], name=label), float(g["noise_scale"])


def compressor_tokens(name, patches_per_camera: int, num_cameras: int, grid: int = 16) -> int:
    """Image tokens of a layout compressor (lever tokens=learned) on cameras of patches_per_camera patches."""
    cfg = torch.load(artifact_path("compress", name), map_location="cpu", weights_only=True, mmap=True)["config"]
    if cfg.get("layout") is None:
        raise ValueError(f"compress={name} has no cell layout: use tokens=pool2")
    if (cfg["cams"], cfg["grid"], grid * grid) != (num_cameras, grid, patches_per_camera):
        raise ValueError(f"compress={name}: trained for {cfg['cams']} cameras of {cfg['grid']}x{cfg['grid']} patches, "
                         f"not {num_cameras} of {patches_per_camera}")
    return len(layout_cells(cfg["layout"], grid)) * num_cameras


def load_compressor(name, device="cpu") -> TokenCompressor:
    ck = _load("compress", name, device)
    comp = TokenCompressor(**ck["config"]).to(device).eval()
    comp.load_state_dict(ck["compressor"])
    comp.requires_grad_(False)
    return comp
