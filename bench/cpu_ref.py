#!/usr/bin/env python
"""Independent eager fp32 reference of pi0.5 on the CPU, with token reduction as explicit operations.

Written from the openpi model definition, sharing no code with the fast lane (only the converted checkpoint), so it
can answer two questions without the GPU queue:
  * is a lossy lane's output what the model really computes under that token set (`check`)?
  * which token reductions does the policy tolerate (bench/token_study.py builds on this module)?

  CUDA_VISIBLE_DEVICES= .venv/bin/python bench/cpu_ref.py golden                 # parity with openpi JAX (fp32 goldens)
  CUDA_VISIBLE_DEVICES= .venv/bin/python bench/cpu_ref.py lane --frames 8        # replay R1 arms from results/r1

Token plans. A `Tokens` object says, per camera, which patch rows form each SigLIP token. A token with several
members starts from the mean of their (patch + position) embeddings; `weight` is added to its attention logits
(log of the member count makes attention treat it as that many copies, "proportional attention", ToMe). Patches in no
token are dropped, or with `frozen` replaced by constant keys/values (their mean over calibration frames).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

GRID, CAMS = 16, 2
IMG_TOKENS = CAMS * GRID * GRID  # RoPE positions of the text start here


@dataclasses.dataclass
class Tokens:
    """members[c][k]: patch indices (0..255) of camera c forming token k. log_size: use proportional attention."""

    members: list[list[list[int]]]
    log_size: bool = True

    @classmethod
    def full(cls) -> "Tokens":
        return cls([[[p] for p in range(GRID * GRID)] for _ in range(CAMS)])

    @classmethod
    def rows(cls, r0: int, r1: int) -> "Tokens":
        return cls([[[p] for p in range(r0 * GRID, r1 * GRID)] for _ in range(CAMS)])

    def counts(self) -> list[int]:
        return [len(m) for m in self.members]

    def weights(self, c: int) -> torch.Tensor | None:
        if not self.log_size or all(len(m) == 1 for m in self.members[c]):
            return None
        return torch.log(torch.tensor([float(len(m)) for m in self.members[c]]))

    def positions(self) -> torch.Tensor:
        """RoPE position of each image token: 256 * camera + (mean member patch), as the lane's kept tokens."""
        return torch.tensor([256.0 * c + float(np.mean(m)) for c in range(CAMS) for m in self.members[c]])


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10_000.0) -> torch.Tensor:
    """x [..., T, D], pos [T] (may be fractional for merged tokens): openpi _apply_rope (split halves)."""
    d = x.shape[-1]
    inv = base ** (-(2.0 / d) * torch.arange(d // 2, dtype=torch.float32))
    rad = pos.float()[:, None] * inv[None]
    cos, sin = torch.cos(rad), torch.sin(rad)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class CpuRef:
    def __init__(self, model_dir: str | pathlib.Path = ROOT / "checkpoints/pi05_droid_vllm"):
        from safetensors.torch import load_file

        self.dir = pathlib.Path(model_dir)
        self.cfg = json.loads((self.dir / "config.json").read_text())
        w: dict[str, torch.Tensor] = {}
        for f in sorted(glob.glob(str(self.dir / "*.safetensors"))):
            w.update(load_file(f))
        self.embed = w.pop("prefix_lm.embed_tokens.weight")  # kept in bf16: indexed only
        # Linear weights are stored [out, in]; keep them transposed for x @ W.
        self.w = {k: (v.float().t().contiguous() if k.endswith("proj.weight") or "dense.weight" in k or ".fc" in k
                      and k.endswith("weight") or "time_mlp" in k and k.endswith("weight")
                      or k == "multi_modal_projector.weight" else v.float()) for k, v in w.items()}
        self.L = self.cfg["text_config"]["num_hidden_layers"]
        self.VL = self.cfg["vision_config"]["num_hidden_layers"]
        self.act: dict[str, tuple[str, frozenset[int] | None]] = {}  # class -> (format, layers or None for all)

    def quantized(self, spec: str) -> "CpuRef":
        """This model with an artifact of scripts/calibrate_quant.py: its dequantised weights (and exact transforms)
        plus its activation fake quantisation, as the R1 screen's `weights=` lanes run it. spec:
        "<artifact>[:<class>=<format>[@<first>-<last>],...]" overrides activation formats per class (prefix_mlp_in,
        prefix_mlp_out, siglip_fc1, siglip_fc2; format fp8_token, nvfp4 or none), optionally on a layer range, with the
        class's other layers at fp8_token."""
        import copy

        from types import SimpleNamespace

        from pi05_vllm.quant_apply import artifact_tensors

        name, _, over = spec.partition(":")
        ns = SimpleNamespace(**{k: SimpleNamespace(**v) if isinstance(v, dict) else v for k, v in self.cfg.items()})
        meta, tensors = artifact_tensors(name, ns)
        new = copy.copy(self)
        new.w = dict(self.w)
        for pname, t in tensors.items():
            if pname == "prefix_lm.embed_tokens.weight":
                new.embed = t
                continue
            parts = {pname: t}
            for fused, names in {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}.items():
                if f".{fused}." in pname:
                    keys = [pname.replace(f".{fused}.", f".{n}.") for n in names]
                    rows = [self.w[k].shape[-1] for k in keys]  # [K, N] stored transposed; biases [N]
                    parts = dict(zip(keys, t.split(rows)))
            for k, v in parts.items():
                if k not in self.w:
                    raise KeyError(f"{name}: {k} is not a parameter of the reference")
                v = v.float()
                new.w[k] = v.t().contiguous() if v.dim() == 2 else v
                if new.w[k].shape != self.w[k].shape:
                    raise ValueError(f"{name}: {k} has shape {tuple(new.w[k].shape)}, expected {tuple(self.w[k].shape)}")
        new.act = {c: (f, None) for c, f in meta["recipe"].get("act", {}).items()}
        for item in filter(None, over.split(",")):
            cls, fmt = item.split("=")
            fmt, _, rng = fmt.partition("@")
            if cls not in ("prefix_mlp_in", "prefix_mlp_out", "siglip_fc1", "siglip_fc2"):
                raise ValueError(f"unknown activation class {cls!r}")
            layers = None
            if rng:
                a, b = rng.split("-")
                layers = frozenset(range(int(a), int(b) + 1))
            new.act[cls] = (fmt, layers)
        return new

    def _aq(self, cls: str, layer: int, x: torch.Tensor) -> torch.Tensor:
        """The class's activation fake quantisation (identity for an unquantised model)."""
        if cls not in self.act:
            return x
        from pi05_vllm.quant_formats import act_fake_quant

        fmt, layers = self.act[cls]
        if layers is not None and layer not in layers:
            fmt = "fp8_token"
        return x if fmt == "none" else act_fake_quant(x, fmt)

    # ------------------------------------------------------------------------------------------- SigLIP
    def patch_embed(self, pixels_u8: torch.Tensor) -> torch.Tensor:
        """[N, 224, 224, 3] uint8 -> [N, 256, 1152] patch + position embeddings."""
        p = "vision_tower.vision_model.embeddings."
        x = pixels_u8.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
        x = F.conv2d(x, self.w[p + "patch_embedding.weight"], self.w[p + "patch_embedding.bias"], stride=14)
        return x.flatten(2).transpose(1, 2) + self.w[p + "position_embedding.weight"]

    def siglip(self, x: torch.Tensor, weight: torch.Tensor | None = None, frozen=None, record=None,
               merge=None) -> torch.Tensor:
        """[T, 1152] input embeddings of one image -> [T, 2048] tokens. weight [T]: per-key logit bias. frozen:
        per layer (K [F, 1152], V [F, 1152], bias [F] or None) of constant extra keys. record: list to append each
        layer's (K, V) [T, 1152] to. merge (layer, fn): before `layer`, fn(x) -> groups of token indices; the
        groups' means continue with log-size weights, and the groups are returned too."""
        W, H, D = self.w, 16, 72
        groups = None
        for i in range(self.VL):
            p = f"vision_tower.vision_model.encoder.layers.{i}."
            if merge is not None and i == merge[0]:
                groups = merge[1](x)
                x = torch.stack([x[g].mean(0) for g in groups])
                weight = torch.log(torch.tensor([float(len(g)) for g in groups]))
            h = F.layer_norm(x, (1152,), W[p + "layer_norm1.weight"], W[p + "layer_norm1.bias"], 1e-6)
            q, k, v = (h @ W[p + f"self_attn.{n}_proj.weight"] + W[p + f"self_attn.{n}_proj.bias"] for n in "qkv")
            if record is not None:
                record.append((k.clone(), v.clone()))
            bias = weight
            if frozen is not None:
                fk, fv, fb = frozen[i]
                k, v = torch.cat([k, fk]), torch.cat([v, fv])
                bias = torch.cat([weight if weight is not None else torch.zeros(len(x)),
                                  fb if fb is not None else torch.zeros(len(fk))])
            q, k, v = (t.view(len(t), H, D).transpose(0, 1) for t in (q, k, v))
            logits = q @ k.transpose(1, 2) * D**-0.5
            if bias is not None:
                logits = logits + bias
            o = (torch.softmax(logits, dim=-1) @ v).transpose(0, 1).reshape(len(x), H * D)
            x = x + o @ W[p + "self_attn.out_proj.weight"] + W[p + "self_attn.out_proj.bias"]
            h = F.layer_norm(x, (1152,), W[p + "layer_norm2.weight"], W[p + "layer_norm2.bias"], 1e-6)
            h = F.gelu(self._aq("siglip_fc1", i, h) @ W[p + "mlp.fc1.weight"] + W[p + "mlp.fc1.bias"], approximate="tanh")
            x = x + self._aq("siglip_fc2", i, h) @ W[p + "mlp.fc2.weight"] + W[p + "mlp.fc2.bias"]
        p = "vision_tower.vision_model.post_layernorm."
        x = F.layer_norm(x, (1152,), W[p + "weight"], W[p + "bias"], 1e-6)
        x = x @ W["multi_modal_projector.weight"] + W["multi_modal_projector.bias"]
        return x if merge is None else (x, groups)

    def image_tokens(self, images_u8, tokens: Tokens | None = None, frozen=None) -> torch.Tensor:
        """Image tokens [sum K_c, 2048] for both cameras under a SigLIP token plan (None: all patches)."""
        tokens = tokens or Tokens.full()
        emb = self.patch_embed(torch.from_numpy(np.stack(images_u8)))
        out = []
        for c in range(CAMS):
            x = torch.stack([emb[c, m].mean(0) for m in tokens.members[c]])
            out.append(self.siglip(x, tokens.weights(c), None if frozen is None else frozen[c]))
        return torch.cat(out)

    # ------------------------------------------------------------------------------------------- Gemma prefix
    def text(self, ids) -> torch.Tensor:
        return self.embed[torch.as_tensor(ids, dtype=torch.long)].float() * 2048**0.5

    def prefix(self, h: torch.Tensor, pos: torch.Tensor, weight: torch.Tensor | None = None, frozen=None,
               record=None, merges=None) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Bidirectional prefix over [P, 2048]; returns per layer (K [P', 256], V [P', 256], key bias or None), RoPE
        applied. frozen: per layer (K_raw, V, pos, bias) of constant extra keys (K_raw before RoPE). merges
        {layer: fn}: before `layer`, fn(h, K_raw of the previous layer) -> groups of row indices covering every row; the
        groups' size-weighted means (hidden state and position) continue with log-size weights, so later layers hold
        fewer keys."""
        W, H, D = self.w, 8, 256
        kv = []
        k_raw = None
        for i in range(self.L):
            p = f"prefix_lm.layers.{i}."
            if merges and i in merges:
                size = torch.ones(len(h)) if weight is None else weight.exp()
                groups = merges[i](h, k_raw)
                tot = torch.stack([size[g].sum() for g in groups])
                h = torch.stack([(h[g] * size[g][:, None]).sum(0) for g in groups]) / tot[:, None]
                pos = torch.stack([(pos[g] * size[g]).sum() for g in groups]) / tot
                weight = torch.log(tot)
            x = rms_norm(h) * (1.0 + W[p + "input_layernorm.weight"])
            q = (x @ W[p + "self_attn.q_proj.weight"]).view(-1, H, D).transpose(0, 1)
            k_raw, v = x @ W[p + "self_attn.k_proj.weight"], x @ W[p + "self_attn.v_proj.weight"]
            if record is not None:
                record.append((k_raw.clone(), v.clone()))
            k, bias = rope(k_raw, pos), weight
            if frozen is not None:
                fk, fv, fpos, fb = frozen[i]
                k, v = torch.cat([k, rope(fk, fpos)]), torch.cat([v, fv])
                bias = torch.cat([weight if weight is not None else torch.zeros(len(h)),
                                  fb if fb is not None else torch.zeros(len(fk))])
            kv.append((k, v, bias))
            if i == self.L - 1:
                break  # the last layer's MLP output feeds nothing the expert reads
            logits = rope(q, pos) @ k.t() * D**-0.5
            if bias is not None:
                logits = logits + bias
            o = (torch.softmax(logits, dim=-1) @ v).transpose(0, 1).reshape(len(h), H * D)
            h = h + o @ W[p + "self_attn.o_proj.weight"]
            x = self._aq("prefix_mlp_in", i, rms_norm(h) * (1.0 + W[p + "post_attention_layernorm.weight"]))
            g = F.gelu(x @ W[p + "mlp.gate_proj.weight"], approximate="tanh")
            h = h + self._aq("prefix_mlp_out", i, g * (x @ W[p + "mlp.up_proj.weight"])) @ W[p + "mlp.down_proj.weight"]
        return kv

    # ------------------------------------------------------------------------------------------- action expert
    def velocity(self, kv, text_len: int, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One expert pass over N independent suffixes sharing one prefix: x_t [N, 15, 32], t [N] -> v [N, 15, 32].
        The suffixes may sit at different timesteps (parallel-in-time samplers, bench/sampler_study.py)."""
        from pi05_vllm.flow import posemb_sincos

        W, H, D = self.w, 8, 256
        S, T = x_t.shape[:2]
        pos = torch.arange(T).float() + IMG_TOKENS + text_len
        times, where = torch.unique(t.float(), return_inverse=True)
        c = F.silu(posemb_sincos(times, 1024) @ W["expert.time_mlp_in.weight"] + W["expert.time_mlp_in.bias"])
        c = F.silu(c @ W["expert.time_mlp_out.weight"] + W["expert.time_mlp_out.bias"])

        def mod(name):  # (scale, shift, gate), each [N, 1, 1024]
            return (c @ W[name + ".dense.weight"] + W[name + ".dense.bias"])[where][:, None].chunk(3, dim=-1)

        h = x_t @ W["expert.action_in_proj.weight"] + W["expert.action_in_proj.bias"]
        for i in range(self.L):
            p = f"expert.layers.{i}."
            scale, shift, gate = mod(p + "input_layernorm")
            x = rms_norm(h) * (1.0 + scale) + shift
            q = rope((x @ W[p + "self_attn.q_proj.weight"]).view(S, T, H, D).transpose(1, 2), pos)  # [S, H, T, D]
            ks = rope(x @ W[p + "self_attn.k_proj.weight"], pos)  # [S, T, D]
            vs = x @ W[p + "self_attn.v_proj.weight"]
            pk, pv, bias = kv[i]
            lp = q @ pk.t() * D**-0.5  # [S, H, T, P]
            if bias is not None:
                lp = lp + bias
            ls = q @ ks.transpose(1, 2)[:, None] * D**-0.5  # [S, H, T, T]
            a = torch.softmax(torch.cat([lp, ls], dim=-1), dim=-1)
            o = a[..., : len(pk)] @ pv + a[..., len(pk):] @ vs[:, None]
            h = h + gate * (o.transpose(1, 2).reshape(S, T, H * D) @ W[p + "self_attn.o_proj.weight"])
            scale, shift, gate = mod(p + "post_attention_layernorm")
            x = rms_norm(h) * (1.0 + scale) + shift
            g = F.gelu(x @ W[p + "mlp.gate_proj.weight"], approximate="tanh")
            h = h + gate * ((g * (x @ W[p + "mlp.up_proj.weight"])) @ W[p + "mlp.down_proj.weight"])
        scale, shift, _ = mod("expert.norm")
        return (rms_norm(h) * (1.0 + scale) + shift) @ W["expert.action_out_proj.weight"] + W["expert.action_out_proj.bias"]

    def denoise(self, kv, text_len: int, noise: torch.Tensor, steps: int = 10) -> torch.Tensor:
        """Euler from t = 1 over [S, 15, 32] noises sharing one prefix -> [S, 15, 32] normalized actions."""
        from pi05_vllm.flow import flow_timesteps

        x_t = noise
        dt = -1.0 / steps
        for t in flow_timesteps(steps):
            x_t = x_t + dt * self.velocity(kv, text_len, x_t, torch.full((len(noise),), t))
        return x_t

    def sample(self, kv, text_len: int, noise: torch.Tensor, schedule: str = "euler10") -> torch.Tensor:
        """denoise() under any schedule of pi05_vllm/sampler.py, in fp32. noise [S, 15, 32]."""
        from pi05_vllm.sampler import ParallelSchedule, get_schedule

        s, n = get_schedule(schedule), len(noise)
        if not isinstance(s, ParallelSchedule):
            x, prev = noise, None
            for t, h, beta in zip(s.times, s.steps, s.betas):
                v = self.velocity(kv, text_len, x, torch.full((n,), t))
                x, prev = x + h * (v if beta == 0.0 else v + beta * (v - prev)), v
            return x

        def at(nodes, xs):  # xs [R, S, 15, 32]: one pass over all R * S suffixes
            t = torch.tensor([s.times[k] for k in nodes]).repeat_interleave(n)
            return self.velocity(kv, text_len, xs.flatten(0, 1), t).view_as(xs)

        vs = at(s.nodes[0], torch.stack([noise * s.times[k] for k in s.nodes[0]]))
        for nodes, w in zip(s.nodes[1:], s.paths):
            vs = torch.cat([vs, at(nodes, noise + torch.einsum("rc,cshd->rshd", torch.tensor(w), vs))])
        return noise + torch.einsum("c,cshd->shd", torch.tensor(s.final), vs)

    @torch.inference_mode()
    def run(self, images_u8, ids, noise: np.ndarray, vis: Tokens | None = None, lm: Tokens | None = None,
            steps: int = 10) -> np.ndarray:
        """Full policy. vis: SigLIP token plan. lm: plan for the prefix (None: the SigLIP tokens as they come;
        otherwise SigLIP runs in full and its outputs are averaged per lm token)."""
        if lm is None:
            img, plan = self.image_tokens(images_u8, vis), vis or Tokens.full()
        else:
            if vis is not None:
                raise ValueError("give either vis or lm")
            feats = self.image_tokens(images_u8)
            img = torch.cat([torch.stack([feats[c * GRID * GRID + torch.tensor(m)].mean(0) for m in lm.members[c]])
                             for c in range(CAMS)])
            plan = lm
        bias = [plan.weights(c) for c in range(CAMS)]
        weight = None
        if any(b is not None for b in bias):
            weight = torch.cat([b if b is not None else torch.zeros(n) for b, n in zip(bias, plan.counts())]
                               + [torch.zeros(len(ids))])
        pos = torch.cat([plan.positions(), IMG_TOKENS + torch.arange(len(ids)).float()])
        kv = self.prefix(torch.cat([img, self.text(ids)]), pos, weight)
        return self.denoise(kv, len(ids), torch.from_numpy(np.asarray(noise, np.float32)), steps).numpy()


# ------------------------------------------------------------------------------------------- checks


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def check_golden(args) -> None:
    """Against openpi JAX run in fp32 (scripts/make_golden.py --compute-dtype float32)."""
    ref = CpuRef(args.model)
    for path in (ROOT / "golden/droid_golden_fp32.npz", ROOT / "golden/pi05_droid_golden_fp32.npz"):
        z = np.load(path)
        n = len([k for k in z.files if k.startswith("tokens_")])
        from pi05_vllm.samples import noise

        errs = []
        for i in range(min(n, args.frames)):
            nz = z[f"noise_{i}"] if f"noise_{i}" in z.files else noise(i)
            got = ref.run(z[f"images_{i}"], z[f"tokens_{i}"], nz[None])[0]
            want = z["actions_norm"][i] if "actions_norm" in z.files else z[f"norm_{i}"]
            errs.append(rel(got, want))
            if i == 0 and "kv_k_0" in z.files:
                emb = torch.cat([ref.image_tokens(z["images_0"]), ref.text(z["tokens_0"])])
                kv = ref.prefix(emb, torch.arange(len(emb)).float())
                print(f"  {path.name} frame 0: embeddings rel {rel(emb.numpy(), z['embeds_0']):.2e}, "
                      f"K rel (last layer) {rel(kv[-1][0].numpy(), z['kv_k_0'][-1]):.2e}", flush=True)
        print(f"{path.name}: actions rel L2 per frame {np.round(errs, 5).tolist()}", flush=True)


def lane_inputs(data: str, clean: int = 512, per_kind: int = 128, model=ROOT / "checkpoints/pi05_droid_vllm"):
    """The exact (images, ids) of scripts/r1_sample.py's frame set, plus the codec."""
    from scripts.r1_sample import frame_set
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.openpi_compat import image_to_uint8
    from pi05_vllm.samples import client_side
    from types import SimpleNamespace

    cfg = json.loads((pathlib.Path(model) / "config.json").read_text())
    codec = Pi05DroidCodec(str(model), SimpleNamespace(**cfg))
    items, _, _ = frame_set(data, clean, per_kind)

    def prepare(obs):
        spec = codec.prompt(codec.observation(client_side(obs)))
        return [image_to_uint8(im, 224) for im in spec["multi_modal_data"]["image"]], spec["prompt_token_ids"]

    return items, prepare, codec


def check_lane(args) -> None:
    """Replay saved R1 arms (same frames, same noises) and compare robot-space samples with the GPU lane's."""
    from scripts.r1_sample import SEEDS

    ref = CpuRef(args.model)
    items, prepare, codec = lane_inputs(args.data)
    arms = {"lossless (null arm)": (glob.glob(str(ROOT / "results/r1/null__lossless__*.npz")), None),
            "patches=letterbox": (glob.glob(str(ROOT / "results/r1/cand__patches=letterbox__*.npz")), Tokens.rows(3, 13))}
    saved = {k: np.load(f[0])["robot"] for k, (f, _) in arms.items()}
    picks = np.linspace(0, 511, args.frames).astype(int).tolist()
    rows = {k: [] for k in arms}
    cross = []
    for f in picks:
        imgs, ids = prepare(items[f][0])
        nz = np.random.default_rng((SEEDS["B"], f)).standard_normal((64, 15, 32), dtype=np.float32)[: args.samples]
        out = {}
        for k, (_, plan) in arms.items():
            t0 = time.time()
            out[k] = codec.actions(ref.run(imgs, ids, nz, vis=plan))[..., :8]
            lane = saved[k][f, : args.samples]
            rows[k].append(rel(out[k][:, :8], lane[:, :8]))
            dt = time.time() - t0
        a, b = out["lossless (null arm)"], out["patches=letterbox"]
        cross.append(rel(b[:, :8], a[:, :8]))
        print(f"frame {f:4d}: " + ", ".join(f"{k}: CPU vs lane {v[-1]:.4f}" for k, v in rows.items())
              + f"; CPU letterbox vs CPU lossless {cross[-1]:.4f} ({dt:.1f} s per run)", flush=True)
    for k, v in rows.items():
        print(f"{k}: CPU vs lane rel L2 mean {np.mean(v):.4f} max {np.max(v):.4f}")
    print(f"effect of dropping the padding (CPU vs CPU): mean {np.mean(cross):.4f} max {np.max(cross):.4f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("golden", "lane"))
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_test.npz"))
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--threads", type=int, default=32)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= : this reference is CPU-only (the shell shares the benchmark GPU)")
    torch.set_num_threads(args.threads)
    (check_golden if args.mode == "golden" else check_lane)(args)


if __name__ == "__main__":
    main()
