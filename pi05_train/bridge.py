"""The prepared track's policy (2026-12-16): Gemma runs between calls, on the frame before the newest one; a call corrects
its stored K/V from the newest frame with a small network and runs the action expert once.

  between calls   prepare(): SigLIP and Gemma, unchanged, on the latest streamed frame -> K/V per layer, plus features
                  of that frame for the network ("stale"). Nothing here counts as call latency. With predict=True its prompt
                  holds the state extrapolated to the next frame instead of the current one.
  on a call       1. the first `vit_layers` SigLIP layers (a trained copy) on the newest images;
                  2. BridgeNet: 2x2 patch cells of (newest features, their change since the earlier frame, the earlier
                     frame's deep features) plus one token for the robot state and its change -> corrections of the
                     image rows' K/V in every layer, and one vector added to the expert's action rows;
                  3. one Euler pass of the action expert (LoRA), or two (passes=2).
  Gemma never sees the newest frame: every report of this track has to say so.

Late reading: the earlier frame's chunk is one step old, so the expert's output j + 1 is the newest frame's action j, with
its noise moved along. Untrained and without any correction this already scores 0.024 where reading it on time scores 0.039
(bench/stale_probe.py). BridgeNet's output layers start at zero, so training starts at that baseline.
"""

from __future__ import annotations

import copy
import dataclasses

import torch
import torch.nn.functional as F
from torch import nn

from pi05_train.model import Pi05Torch, pack_prefix, rope

CELLS = 8  # 2x2 patch cells per side: 64 tokens per camera


@dataclasses.dataclass(frozen=True)
class BridgeConfig:
    vit_layers: int = 8
    width: int = 1024
    depth: int = 4
    heads: int = 16
    stale_layers: tuple[int, ...] = (0, 9, 17)  # Gemma layers whose inputs on the earlier frame the network sees
    late: int = 1  # steps between the earlier frame and the newest one
    cams: int = 2
    layers: int = 18
    vit_dim: int = 1152
    text_dim: int = 2048
    expert_dim: int = 1024
    state_dim: int = 8
    state_token: bool = True  # False: the state is added to every cell and cond reads the cells' mean (128 rows, not 129)
    passes: int = 1  # Euler passes of the expert
    predict: bool = False  # the earlier frame's prompt holds the state predicted for the newest one (predict_state)
    kv_from: int = 0  # only Gemma layers from here on are corrected (layers 12-17 carry nearly all of it: bridge_oracle.py)


def cells(x: torch.Tensor, cams: int) -> torch.Tensor:
    """[B, cams * 256, D] -> [B, cams * 64, 4 D]: the four patches of every 2x2 cell side by side, raster order."""
    b, _, d = x.shape
    x = x.view(b, cams, CELLS, 2, CELLS, 2, d).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(b, cams * CELLS * CELLS, 4 * d)


def uncells(y: torch.Tensor, cams: int) -> torch.Tensor:
    """Inverse of cells(): [B, cams * 64, 4 D] -> [B, cams * 256, D]."""
    b, _, d4 = y.shape
    y = y.view(b, cams, CELLS, CELLS, 2, 2, d4 // 4).permute(0, 1, 2, 4, 3, 5, 6)
    return y.reshape(b, cams * 4 * CELLS * CELLS, d4 // 4)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.down(F.gelu(self.up(self.n2(x)), approximate="tanh"))


class BridgeNet(nn.Module):
    def __init__(self, cfg: BridgeConfig):
        super().__init__()
        self.cfg, d = cfg, cfg.width
        n = cfg.cams * CELLS * CELLS
        self.in_new = nn.Linear(4 * cfg.vit_dim, d)
        self.in_diff = nn.Linear(4 * cfg.vit_dim, d, bias=False)
        self.in_stale = nn.Linear(len(cfg.stale_layers) * cfg.text_dim, d, bias=False)
        self.pos = nn.Parameter(torch.randn(n, d) * 0.02)
        self.in_state = nn.Sequential(nn.Linear((2 + cfg.predict) * cfg.state_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, cfg.heads) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(d)
        self.out_kv = nn.Linear(d, 4 * (cfg.layers - cfg.kv_from) * 512)
        self.out_cond = nn.Linear(d, cfg.expert_dim)
        for m in (self.out_kv, self.out_cond):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # RMS change of K and V between neighbouring frames per layer (calibrate()): the outputs' unit
        self.register_buffer("kv_unit", torch.ones(cfg.layers - cfg.kv_from, 2))

    def stale_tokens(self, stale: torch.Tensor) -> torch.Tensor:
        """[B, cams * 64, width] from the earlier frame's features: computed between calls."""
        return self.in_stale(stale)

    def forward(self, f_new: torch.Tensor, f_old: torch.Tensor, stale_tok: torch.Tensor, s_new: torch.Tensor,
                s_old: torch.Tensor, s_pred: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """f_* [B, cams * 256, vit_dim]; s_* [B, state_dim] normalised (s_pred: the prompt's, with predict). Returns (dK, dV)
        [layers - kv_from, B, cams * 256, 256] (dK before its rotation) and cond [B, expert_dim]."""
        c = self.cfg
        a, b = F.layer_norm(f_new, (c.vit_dim,)), F.layer_norm(f_old, (c.vit_dim,))
        x = self.in_new(cells(a, c.cams)) + self.in_diff(cells(4.0 * (a - b), c.cams)) + stale_tok + self.pos
        s = [s_new, 16.0 * (s_new - s_old)] + ([16.0 * (s_new - s_pred)] if c.predict else [])
        s = self.in_state(torch.cat(s, dim=-1))[:, None]
        x = torch.cat([x, s.to(x.dtype)], dim=1) if c.state_token else x + s.to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x, glob = (x[:, :-1], x[:, -1]) if c.state_token else (x, x.mean(1))
        y = uncells(self.out_kv(x), c.cams)  # [B, cams * 256, corrected layers * 512]
        y = y.view(*y.shape[:2], c.layers - c.kv_from, 2, 256).permute(2, 3, 0, 1, 4)  # [layers, 2, B, rows, 256]
        y = y * self.kv_unit[:, :, None, None, None].to(y.dtype)
        return y[:, 0], y[:, 1], self.out_cond(glob)


class Bridge:
    """model: the policy's weights (Pi05Torch; its expert's LoRA installed by the caller). fast: the trained copy of SigLIP's
    embedding and first layers, fp32 masters."""

    def __init__(self, model: Pi05Torch, cfg: BridgeConfig, seed: int = 0):
        self.m, self.cfg = model, cfg
        if cfg.layers != model.L or cfg.expert_dim != model.width:
            raise ValueError(f"BridgeConfig for {cfg.layers} layers, width {cfg.expert_dim}: the model has {model.L}, {model.width}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = BridgeNet(cfg).to(model.device)
        keep = tuple(f"vision_tower.vision_model.encoder.layers.{i}." for i in range(cfg.vit_layers))
        names = [k for k in model.w if k.startswith("vision_tower.vision_model.embeddings.") or k.startswith(keep)]
        if len(names) <= 3:
            raise ValueError("no SigLIP layers found for the fast tower")
        self.fast = {k: model.w[k].detach().float().clone().requires_grad_(True) for k in names}

    def state_dict(self) -> dict:
        return {"cfg": dataclasses.asdict(self.cfg), "net": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                "fast": {k: v.detach().cpu() for k, v in self.fast.items()}}

    @torch.no_grad()
    def load_state_dict(self, st: dict) -> None:
        want = {**dataclasses.asdict(self.cfg), "stale_layers": list(self.cfg.stale_layers)}
        old = {"state_token": True, "passes": 1, "predict": False, "kv_from": 0}  # b1 was saved before these existed
        if {**old, **st["cfg"], "stale_layers": list(st["cfg"]["stale_layers"])} != want:
            raise ValueError(f"saved for {st['cfg']}, not {want}")
        self.net.load_state_dict(st["net"])
        for k, v in self.fast.items():
            v.copy_(st["fast"][k].to(v.device, v.dtype))

    def features(self, imgs: torch.Tensor) -> torch.Tensor:
        """The fast tower: [B, cams, 224, 224, 3] uint8 -> [B, cams * 256, vit_dim]."""
        m = copy.copy(self.m)
        m.lora, m.w = {}, {k: v.to(self.m.dtype) for k, v in self.fast.items()}
        b, p = imgs.shape[0], "vision_tower.vision_model.embeddings."
        x = imgs.flatten(0, 1).permute(0, 3, 1, 2).to(m.dtype) / 255.0 * 2.0 - 1.0
        x = F.conv2d(x, m.w[p + "patch_embedding.weight"], m.w[p + "patch_embedding.bias"], stride=14)
        x = x.flatten(2).transpose(1, 2) + m.w[p + "position_embedding.weight"]
        for i in range(self.cfg.vit_layers):
            x = m._vision_layer(i, x)
        return x.reshape(b, -1, self.cfg.vit_dim)

    @torch.no_grad()
    def prepare(self, imgs: torch.Tensor, ids: list[list[int]]) -> dict:
        """The work between calls: the full prefix on the earlier frame, and its features for the network."""
        rec = dict.fromkeys(self.cfg.stale_layers)
        h, pos, valid, pos0 = pack_prefix(self.m, imgs, ids)
        kv = self.m.prefix(h, pos, valid, skip=1, record=rec)
        ni = self.cfg.cams * 256
        b, n = h.shape[0], self.cfg.cams * CELLS * CELLS
        stale = [F.layer_norm(rec[i][:, :ni].float(), (self.cfg.text_dim,)) for i in self.cfg.stale_layers]
        stale = torch.cat([cells(s, self.cfg.cams).view(b, n, 4, -1).mean(2) for s in stale], dim=-1)
        return {"kv": kv, "valid": valid, "pos0": pos0, "pos": pos[:, :ni], "stale": stale}

    @torch.no_grad()
    def calibrate(self, pairs) -> None:
        """Sets the outputs' unit from [(earlier, newest)] prepare() results of neighbouring frames."""
        ni, acc = self.cfg.cams * 256, torch.zeros_like(self.net.kv_unit)
        for old, new in pairs:
            for i, ((k0, v0), (k1, v1)) in enumerate(zip(old["kv"][self.cfg.kv_from:], new["kv"][self.cfg.kv_from:])):
                acc[i, 0] += (k1 - k0)[:, :ni].float().pow(2).mean()
                acc[i, 1] += (v1 - v0)[:, :ni].float().pow(2).mean()
        self.net.kv_unit.copy_((acc / len(pairs)).sqrt())

    def correct(self, prep: dict, new: torch.Tensor, old: torch.Tensor, s_new: torch.Tensor, s_old: torch.Tensor,
                s_pred: torch.Tensor | None = None, f: torch.Tensor | None = None):
        """(K/V corrected from the newest frame, cond). f: the features of (newest, earlier) frames, if already there."""
        ni, dt, k0 = self.cfg.cams * 256, self.m.dtype, self.cfg.kv_from
        if f is None:
            f = self.features(torch.cat([new, old]))  # in production f_old comes from between the calls
        with torch.autocast(self.m.device.type, dtype=torch.bfloat16, enabled=dt == torch.bfloat16):
            dk, dv, cond = self.net(*f.chunk(2), self.net.stale_tokens(prep["stale"]), s_new, s_old, s_pred)
        kv = list(prep["kv"][:k0])
        for i, (k, v) in enumerate(prep["kv"][k0:]):
            k = torch.cat([k[:, :ni] + rope(dk[i], prep["pos"]).to(dt), k[:, ni:]], dim=1)
            v = torch.cat([v[:, :ni] + dv[i].to(dt), v[:, ni:]], dim=1)
            kv.append((k, v))
        return kv, cond

    def unexplained(self, kv, old: dict, new: dict) -> torch.Tensor:
        """[corrected layers, 2] (K, V): the squared error of the image rows' K/V against the newest frame's true ones, as a
        share of the change since the earlier frame (1: no better than the stored K/V). new: prepare() on the newest frame with the
        earlier frame's prompt, so the rows line up."""
        ni = self.cfg.cams * 256
        out, k0 = [], self.cfg.kv_from
        for x, o, n in zip(kv[k0:], old["kv"][k0:], new["kv"][k0:]):
            for a, b, c in zip(x, o, n):
                c = c[:, :ni].float()
                out.append((a[:, :ni].float() - c).pow(2).sum() / (b[:, :ni].float() - c).pow(2).sum().clamp_min(1e-6))
        return torch.stack(out).view(-1, 2)

    def act(self, kv, prep: dict, eps: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        """Euler passes from eps [B, S, H, A], read late: returns [B, S, H - late, A], action j starting from eps[j]."""
        late, k = self.cfg.late, self.cfg.passes
        x = torch.roll(eps, late, dims=2)
        for i in range(k):
            t = torch.full(x.shape[:2], 1.0 - i / k, device=x.device)
            x = x - self.m.velocity(kv, prep["valid"], prep["pos0"], x, t, cond=cond) / k
        return x[:, :, late:]


def load_bridge(path, model_dir=None, device: str = "cuda", average: bool = True) -> Bridge:
    """A trained policy from train_bridge.py's bridge.pt: the original weights, the expert's LoRA installed, and (average)
    the averaged weights, which is what its dev evaluation scored."""
    from pi05_train.distill import LoRA

    st = torch.load(path, map_location="cpu", weights_only=False)
    m = Pi05Torch(model_dir or st["args"]["model"], device=device, dtype=torch.bfloat16)
    cfg = BridgeConfig(**{**st["bridge"]["cfg"], "stale_layers": tuple(st["bridge"]["cfg"]["stale_layers"])})
    br = Bridge(m, cfg)
    br.load_state_dict(st["bridge"])
    lora = LoRA.from_state(m, st["lora"])
    if average:
        params = lora.parameters() + list(br.net.parameters()) + list(br.fast.values())
        with torch.no_grad():
            for p, a in zip(params, st["ema"]["avg"], strict=True):
                p.copy_(a.to(p.device, p.dtype))
    lora.install(m)
    return br


def export(path, out_dir, model_dir=None, device: str = "cuda") -> None:
    """A trained bridge.pt -> a serving checkpoint: the original weights with the expert's (averaged) LoRA merged, and
    <out_dir>/bridge.pt for pi05_vllm/prepared.py: the averaged network and SigLIP copy, and the merged expert linears
    ("expert"), so that it also runs beside a lane on the original checkpoint."""
    import pathlib

    from pi05_train.distill import LoRA, export_checkpoint

    br = load_bridge(path, model_dir, device)
    lora = LoRA.__new__(LoRA)
    lora.ab = {n: (a, b) for n, (a, b, _) in br.m.lora.items()}
    lora.scale = next(iter(br.m.lora.values()))[2]
    merged = lora.merged(br.m.w)
    export_checkpoint(str(br.m.dir), merged, br.m.cfg, out_dir,
                      {"run": str(path), "mode": "bridge", "levers": f"schedule=euler{br.cfg.passes},depth=skip:1",
                       "prepared": dataclasses.asdict(br.cfg)})
    expert = {k: merged[k].detach().to("cpu", torch.bfloat16) for n in lora.ab for k in [n + ".weight"]}
    torch.save({**br.state_dict(), "expert": expert}, pathlib.Path(out_dir) / "bridge.pt")


if __name__ == "__main__":
    import sys

    export(sys.argv[1], sys.argv[2])  # python -m pi05_train.bridge results/train/b1/bridge.pt checkpoints/b1
