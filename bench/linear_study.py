#!/usr/bin/env python
"""Closed-form stand-ins for expensive prefix and SigLIP layers, studied on the CPU (bench/cpu_ref.py).

The prefix MLPs hold about 90% of each layer's weights, and skipping whole layers fails the R1 gate because the skipped
layers' keys and values are then projected from a stale hidden state. Both stand-ins here are ridge regressions fitted on
other DROID dev episodes; the pi0.5 weights are untouched. Image tokens get a constant per patch position (it absorbs what
the fixed letterbox padding contributes), text tokens one constant; rows are weighted by 1 / rms(h)^2, since every reader
of the residual stream normalises it.

  lin:<a>-<b>   prefix layers a..b: MLP(x) -> x M + c (2048 x 2048 instead of 2 x 2048 x 16384 + 16384 x 2048)
  seq:<a>-<b>   the same, fitted layer by layer on the student's own states towards the teacher's next state, so a layer's
                map also corrects the errors of the maps before it
  prn:<a>-<b>:<K>  as seq, but the K hidden units (of 16384) that a linear map explains worst stay, with their original
                weights: MLP(x) -> sum over kept units + x M + c. The units are picked per layer by residual output energy
  cut:<c>       prefix layers 0..c-1 run; layer c's keys/values are exact, deeper ones are read out of layer c's input by
                fitted [2048 x 512] maps (c = 17 - N skipped layers)
  skip:<c>      the same without a fit (the lane's depth=skip:N): the original projections applied to the stale state
  vlin:<a>-<b>  SigLIP layers a..b: MLP(x) -> x M + c (1152 x 1152)
  vcut:<c>      SigLIP layers 0..c-1 run, then one fitted map [1152 x 2048] gives the image tokens
Combine with "+": "vcut:20+seq:10-16".

  CUDA_VISIBLE_DEVICES= .venv/bin/python bench/linear_study.py --variants "lin:12-16;cut:13" [--fit-frames 96]

Frames, noises and statistics are bench/token_study.py's (its base_<F>x<S>.npz is the reference). Results go to
results/linear_study/<name>.json.
"""

from __future__ import annotations

import argparse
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

from bench.cpu_ref import CAMS, GRID, IMG_TOKENS, CpuRef, lane_inputs, rms_norm, rope  # noqa: E402

H, D = 8, 256
VPOS = CAMS * GRID * GRID


class LinearMap:
    """y = (x - mx) B + my with per-position means for the first n_pos rows of every frame and one mean for the rest;
    separate B for the two kinds of rows. Fitted from accumulated moments."""

    def __init__(self, dx: int, dy: int, n_pos: int, text: bool):
        self.n, self.dx, self.dy, self.text = n_pos, dx, dy, text
        z = lambda *s: torch.zeros(*s, dtype=torch.float64)  # noqa: E731
        self.w0, self.sx, self.sy = z(n_pos), z(n_pos, dx), z(n_pos, dy)
        self.xx, self.xy, self.yy = z(dx, dx), z(dx, dy), 0.0
        if text:
            self.tw, self.tsx, self.tsy, self.txx, self.txy, self.tyy = 0.0, z(dx), z(dy), z(dx, dx), z(dx, dy), 0.0

    def add(self, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> None:
        n = self.n
        s = w.sqrt()[:, None]
        xs, ys = x * s, y * s
        a, b = xs[:n], ys[:n]
        self.xx += (a.T @ a).double()
        self.xy += (a.T @ b).double()
        self.yy += float((b.double() ** 2).sum())
        self.w0 += w[:n].double()
        self.sx += (x[:n] * w[:n, None]).double()
        self.sy += (y[:n] * w[:n, None]).double()
        if self.text:
            a, b = xs[n:], ys[n:]
            self.txx += (a.T @ a).double()
            self.txy += (a.T @ b).double()
            self.tyy += float((b.double() ** 2).sum())
            self.tw += float(w[n:].sum())
            self.tsx += (x[n:] * w[n:, None]).sum(0).double()
            self.tsy += (y[n:] * w[n:, None]).sum(0).double()

    @staticmethod
    def _solve(xx, xy, ridge):
        lam = ridge * xx.diagonal().mean()
        return torch.linalg.solve(xx + lam * torch.eye(len(xx), dtype=xx.dtype), xy)

    def fit(self, ridge: float) -> "LinearMap":
        mx, my = self.sx / self.w0[:, None], self.sy / self.w0[:, None]
        cxx, cxy = self.xx - self.sx.T @ mx, self.xy - self.sx.T @ my
        B = self._solve(cxx, cxy, ridge)
        cyy = self.yy - float((self.sy * my).sum())
        self.r2 = [1.0 - float((cyy - 2 * (B * cxy).sum() + (B * (cxx @ B)).sum()) / cyy)]
        self.B, self.mx, self.my = B.float(), mx.float(), my.float()
        if self.text:
            mx, my = self.tsx / self.tw, self.tsy / self.tw
            cxx, cxy = self.txx - torch.outer(self.tsx, mx), self.txy - torch.outer(self.tsx, my)
            B = self._solve(cxx, cxy, ridge)
            cyy = self.tyy - float((self.tsy * my).sum())
            self.r2.append(1.0 - float((cyy - 2 * (B * cxy).sum() + (B * (cxx @ B)).sum()) / cyy))
            self.tB, self.tmx, self.tmy = B.float(), mx.float(), my.float()
        for k in ("xx", "xy", "sx", "sy", "txx", "txy"):
            self.__dict__.pop(k, None)
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n = self.n
        y = (x[:n] - self.mx) @ self.B + self.my
        return y if not self.text else torch.cat([y, (x[n:] - self.tmx) @ self.tB + self.tmy])


# ------------------------------------------------------------------------------------------- prefix, in halves
def attn_half(ref: CpuRef, i: int, h: torch.Tensor, pos: torch.Tensor):
    """-> (h after attention, MLP input x, K before RoPE, V) of prefix layer i."""
    W, p = ref.w, f"prefix_lm.layers.{i}."
    x = rms_norm(h) * (1.0 + W[p + "input_layernorm.weight"])
    q = (x @ W[p + "self_attn.q_proj.weight"]).view(-1, H, D).transpose(0, 1)
    k, v = x @ W[p + "self_attn.k_proj.weight"], x @ W[p + "self_attn.v_proj.weight"]
    a = torch.softmax(rope(q, pos) @ rope(k, pos).t() * D**-0.5, dim=-1)
    h = h + (a @ v).transpose(0, 1).reshape(len(h), H * D) @ W[p + "self_attn.o_proj.weight"]
    return h, rms_norm(h) * (1.0 + W[p + "post_attention_layernorm.weight"]), k, v


def mlp(ref: CpuRef, i: int, x: torch.Tensor) -> torch.Tensor:
    W, p = ref.w, f"prefix_lm.layers.{i}.mlp."
    return (F.gelu(x @ W[p + "gate_proj.weight"], approximate="tanh") * (x @ W[p + "up_proj.weight"])) @ W[p + "down_proj.weight"]


def row_weight(h: torch.Tensor) -> torch.Tensor:
    return 1.0 / h.pow(2).mean(-1).clamp_min(1e-6)


def project_kv(ref: CpuRef, i: int, h: torch.Tensor):
    W, p = ref.w, f"prefix_lm.layers.{i}."
    x = rms_norm(h) * (1.0 + W[p + "input_layernorm.weight"])
    return x @ W[p + "self_attn.k_proj.weight"], x @ W[p + "self_attn.v_proj.weight"]


def run_prefix(ref: CpuRef, h: torch.Tensor, pos: torch.Tensor, maps: dict[int, LinearMap], cut=None, readout=None):
    """Per-layer (K with RoPE, V, None) as CpuRef.prefix returns them. cut (with readout None: stale projections)."""
    kv = []
    out: torch.Tensor | None = None
    for i in range(ref.L):
        if cut is not None and i > cut:
            if readout is None:
                k, v = project_kv(ref, i, h)
            else:
                assert out is not None
                j = (i - cut - 1) * 2 * D
                k, v = out[:, j : j + D], out[:, j + D : j + 2 * D]
            kv.append((rope(k, pos), v, None))
            continue
        if i == cut or i == ref.L - 1:
            k, v = project_kv(ref, i, h)
            kv.append((rope(k, pos), v, None))
            if i == cut and readout is not None:
                out = readout(rms_norm(h))
            continue
        h, x, k, v = attn_half(ref, i, h, pos)
        kv.append((rope(k, pos), v, None))
        h = h + (maps[i](x) if i in maps else mlp(ref, i, x))
    return kv


# ------------------------------------------------------------------------------------------- SigLIP
def siglip_halves(ref: CpuRef, i: int, x: torch.Tensor):
    """x [2, 256, 1152] -> (x after attention, MLP input) of SigLIP layer i."""
    W, p = ref.w, f"vision_tower.vision_model.encoder.layers.{i}."
    h = F.layer_norm(x, (1152,), W[p + "layer_norm1.weight"], W[p + "layer_norm1.bias"], 1e-6)
    q, k, v = ((h @ W[p + f"self_attn.{n}_proj.weight"] + W[p + f"self_attn.{n}_proj.bias"]).view(*h.shape[:2], 16, 72)
               .transpose(1, 2) for n in "qkv")
    o = (torch.softmax(q @ k.transpose(-1, -2) * 72**-0.5, dim=-1) @ v).transpose(1, 2).reshape(h.shape)
    x = x + o @ W[p + "self_attn.out_proj.weight"] + W[p + "self_attn.out_proj.bias"]
    return x, F.layer_norm(x, (1152,), W[p + "layer_norm2.weight"], W[p + "layer_norm2.bias"], 1e-6)


def siglip_mlp(ref: CpuRef, i: int, h: torch.Tensor) -> torch.Tensor:
    W, p = ref.w, f"vision_tower.vision_model.encoder.layers.{i}.mlp."
    return F.gelu(h @ W[p + "fc1.weight"] + W[p + "fc1.bias"], approximate="tanh") @ W[p + "fc2.weight"] + W[p + "fc2.bias"]


def post_ln(ref: CpuRef, x: torch.Tensor) -> torch.Tensor:
    W, p = ref.w, "vision_tower.vision_model.post_layernorm."
    return F.layer_norm(x, (1152,), W[p + "weight"], W[p + "bias"], 1e-6)


def run_siglip(ref: CpuRef, emb: torch.Tensor, maps: dict[int, LinearMap], cut=None, readout=None) -> torch.Tensor:
    x = emb
    for i in range(ref.VL if cut is None else cut):
        x, h = siglip_halves(ref, i, x)
        x = x + (maps[i](h.flatten(0, 1)).view_as(x) if i in maps else siglip_mlp(ref, i, h))
    x = post_ln(ref, x).flatten(0, 1)
    if cut is not None:
        return readout(x)
    return x @ ref.w["multi_modal_projector.weight"] + ref.w["multi_modal_projector.bias"]


# ------------------------------------------------------------------------------------------- fits
def span(s: str) -> list[int]:
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def fit_teacher(ref: CpuRef, frames, lins: set[int], cuts: set[int], ridge: float, t0: float):
    """One teacher sweep: MLP maps of `lins` and K/V read-outs of `cuts`, all on the teacher's states."""
    hs = [e.clone() for e, _ in frames]
    maps, stale = {}, {}
    outs = {c: LinearMap(2048, 2 * D * (ref.L - 1 - c), IMG_TOKENS, True) for c in cuts}
    ys: dict[int, list] = {c: [[] for _ in frames] for c in cuts}
    for i in range(ref.L):
        if i in cuts:
            stale[i] = [(rms_norm(h), row_weight(h)) for h in hs]
        m = LinearMap(2048, 2048, IMG_TOKENS, True) if i in lins else None
        for f, (_, pos) in enumerate(frames):
            if i == ref.L - 1:
                k, v = project_kv(ref, i, hs[f])
            else:
                h, x, k, v = attn_half(ref, i, hs[f], pos)
                y = mlp(ref, i, x)
                if m is not None:
                    m.add(x, y, row_weight(h + y))
                hs[f] = h + y
            for c in cuts:
                if i > c:
                    ys[c][f].append(torch.cat([k, v], dim=-1))
        if m is not None:
            maps[i] = m.fit(ridge)
            print(f"layer {i:2d} MLP -> linear: R2 image {m.r2[0]:.3f}, text {m.r2[1]:.3f} ({time.time() - t0:.0f} s)", flush=True)
    for c in cuts:
        for f in range(len(frames)):
            x, w = stale[c][f]
            outs[c].add(x, torch.cat(ys[c][f], dim=-1), torch.ones_like(w))
        outs[c].fit(ridge)
        print(f"cut {c}: read-out of layers {c + 1}-{ref.L - 1}: R2 image {outs[c].r2[0]:.3f}, text {outs[c].r2[1]:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return maps, outs


class KeptUnits:
    """The MLP restricted to some hidden units (original weights)."""

    def __init__(self, ref: CpuRef, layer: int, idx: torch.Tensor):
        W, p = ref.w, f"prefix_lm.layers.{layer}.mlp."
        self.g, self.u = (W[p + n][:, idx].contiguous() for n in ("gate_proj.weight", "up_proj.weight"))
        self.d = W[p + "down_proj.weight"][idx].contiguous()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (F.gelu(x @ self.g, approximate="tanh") * (x @ self.u)) @ self.d


class PrunedMLP:
    def __init__(self, kept: KeptUnits | None, rest: LinearMap):
        self.kept, self.rest = kept, rest

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = self.rest(x)
        return y if self.kept is None else y + self.kept(x)


def unit_ranking(ref: CpuRef, layer: int, held, ridge: float) -> torch.Tensor:
    """Hidden units of a prefix MLP by decreasing output energy that no linear map of x (plus the per-position constants)
    explains: Var(a_k | x) * |down_k|^2, for image and text rows separately, each normalised, then summed."""
    W, p = ref.w, f"prefix_lm.layers.{layer}.mlp."
    G, U, dn = W[p + "gate_proj.weight"], W[p + "up_proj.weight"], W[p + "down_proj.weight"].pow(2).sum(1)
    n, nh = IMG_TOKENS, G.shape[1]
    total = torch.zeros(nh, dtype=torch.float64)
    xs, acts, ws = [], [], []
    for h, x in held:
        xs.append(x)
        acts.append(F.gelu(x @ G, approximate="tanh") * (x @ U))
        ws.append(row_weight(h))
    for region in ("image", "text"):
        if region == "image":  # subtract each position's weighted mean over the frames
            w = torch.stack([v[:n] for v in ws])
            X, A = torch.stack([v[:n] for v in xs]), torch.stack([v[:n] for v in acts])
            s = w.sum(0)[..., None]
            X = X - (X * w[..., None]).sum(0) / s
            A -= (A * w[..., None]).sum(0) / s
            X, A, w = X.flatten(0, 1), A.flatten(0, 1), w.flatten()
        else:
            w, X, A = torch.cat([v[n:] for v in ws]), torch.cat([v[n:] for v in xs]), torch.cat([v[n:] for v in acts])
            X = X - (X * w[:, None]).sum(0) / w.sum()
            A = A - (A * w[:, None]).sum(0) / w.sum()
        sq = w.sqrt()[:, None]
        X, A = X * sq, A * sq
        xx, xa = (X.T @ X).double(), (X.T @ A).double()
        lam = ridge * xx.diagonal().mean()
        sol = torch.linalg.solve(xx + lam * torch.eye(len(xx), dtype=xx.dtype), xa)
        res = (A.double().pow(2).sum(0) - (sol * xa).sum(0)).clamp_min(0) * dn.double()
        total += res / res.sum()
        del A, X
    return torch.argsort(total, descending=True)


class Teacher:
    """The unmodified prefix's states after every layer on the fit frames, computed once and shared by all fits."""

    def __init__(self, ref: CpuRef, frames, last: int, t0: float):
        self.after = []
        hs = [e for e, _ in frames]
        for i in range(last + 1):
            nxt = []
            for h, (_, pos) in zip(hs, frames):
                h, x, _, _ = attn_half(ref, i, h, pos)
                nxt.append(h + mlp(ref, i, x))
            self.after.append(nxt)
            hs = nxt
        print(f"teacher states of layers 0-{last} on {len(frames)} frames ({time.time() - t0:.0f} s)", flush=True)


RANKINGS: dict[int, torch.Tensor] = {}  # layer -> units, from the teacher's states (shared by every K)


def fit_sequential(ref: CpuRef, frames, teacher: Teacher, layers: list[int], keep: int, ridge: float, t0: float,
                   rank_frames: int = 48) -> dict[int, PrunedMLP]:
    """Maps fitted in order on the student's states, each aiming at the teacher's state after its layer."""
    first = min(layers)
    stud = [h.clone() for h in (teacher.after[first - 1] if first else [e for e, _ in frames])]
    maps = {}
    for i in range(first, max(layers) + 1):
        if i not in layers:
            for f, (_, pos) in enumerate(frames):
                h, x, _, _ = attn_half(ref, i, stud[f], pos)
                stud[f] = h + mlp(ref, i, x)
            continue
        kept = None
        if keep:
            if i not in RANKINGS:
                pre = teacher.after[i - 1] if i else [e for e, _ in frames]
                sub = range(0, len(frames), max(1, len(frames) // rank_frames))
                RANKINGS[i] = unit_ranking(ref, i, [attn_half(ref, i, pre[f], frames[f][1])[:2] for f in sub], ridge)
            kept = KeptUnits(ref, i, RANKINGS[i][:keep].sort().values)
        m = LinearMap(2048, 2048, IMG_TOKENS, True)
        held = []
        for f, (_, pos) in enumerate(frames):
            h, x, _, _ = attn_half(ref, i, stud[f], pos)
            t = teacher.after[i][f]
            if kept is not None:
                h = h + kept(x)
            m.add(x, t - h, row_weight(t))
            held.append((h, x))
        maps[i] = PrunedMLP(kept, m.fit(ridge))
        stud = [h + m(x) for h, x in held]
        err = np.mean([float(((s - t).pow(2).mean(-1) * row_weight(t)).mean()) ** 0.5
                       for s, t in zip(stud, teacher.after[i])])
        print(f"fit {layers[0]}-{layers[-1]} keep {keep}, layer {i:2d}: R2 of the rest: image {m.r2[0]:.3f}, text "
              f"{m.r2[1]:.3f}; state error {err:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return maps


def fit_siglip(ref: CpuRef, embs, lins: set[int], cuts: set[int], ridge: float, t0: float):
    xs = [e.clone() for e in embs]
    maps, at = {}, {}
    for i in range(ref.VL):
        if i in cuts:
            at[i] = [post_ln(ref, x).flatten(0, 1) for x in xs]
        m = LinearMap(1152, 1152, VPOS, False) if i in lins else None
        for f, x in enumerate(xs):
            x, h = siglip_halves(ref, i, x)
            y = siglip_mlp(ref, i, h)
            if m is not None:
                m.add(h.flatten(0, 1), y.flatten(0, 1), row_weight((x + y).flatten(0, 1)))
            xs[f] = x + y
        if m is not None:
            maps[i] = m.fit(ridge)
    if maps:
        print("SigLIP MLP -> linear, R2 per layer: " + " ".join(f"{i}:{m.r2[0]:.2f}" for i, m in maps.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    W = ref.w
    toks = [post_ln(ref, x).flatten(0, 1) @ W["multi_modal_projector.weight"] + W["multi_modal_projector.bias"] for x in xs]
    outs = {}
    for c in cuts:
        m = LinearMap(1152, 2048, VPOS, False)
        for x, y in zip(at[c], toks):
            m.add(x, y, row_weight(y))
        outs[c] = m.fit(ridge)
        print(f"vcut {c}: R2 {m.r2[0]:.3f} ({time.time() - t0:.0f} s)", flush=True)
    return maps, outs, toks


# ------------------------------------------------------------------------------------------- study
@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", required=True, help="';'-separated")
    p.add_argument("--name", default="study")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--fit-frames", type=int, default=96)
    p.add_argument("--ridge", type=float, default=1e-3, help="relative to the mean input variance")
    p.add_argument("--threads", type=int, default=24)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (CPU only)")
    torch.set_num_threads(args.threads)
    from scripts.dist_gate import H as EXEC
    from scripts.dist_gate import per_frame, seed_std

    specs = {}
    for v in filter(None, args.variants.split(";")):
        parts = dict(x.split(":", 1) for x in v.split("+"))
        if (set(parts) - {"lin", "seq", "prn", "cut", "skip", "vlin", "vcut"} or len({"cut", "skip"} & set(parts)) > 1
                or len({"lin", "seq", "prn"} & set(parts)) > 1):
            raise SystemExit(f"bad variant {v!r}")
        if "seq" in parts:
            parts["prn"] = parts.pop("seq") + ":0"
        specs[v] = parts
    lins = {i for s in specs.values() if "lin" in s for i in span(s["lin"])}
    cuts = {int(s["cut"]) for s in specs.values() if "cut" in s}
    prns = sorted({s["prn"] for s in specs.values() if "prn" in s})
    vlins = {i for s in specs.values() if "vlin" in s for i in span(s["vlin"])}
    vcuts = {int(s["vcut"]) for s in specs.values() if "vcut" in s}

    ref = CpuRef(args.model)
    items, prepare, codec = lane_inputs(args.data, len(np.load(args.data)["source"]), 0, args.model)
    by_ep: dict[int, list[int]] = {}
    for i, (*_, ep) in enumerate(items):
        by_ep.setdefault(ep, []).append(i)
    eps = list(by_ep.values())
    study = [e[0] for e in eps[: args.frames]]
    rest = eps[max(args.frames, 32) :]  # never an episode of the study frames
    fit_set = [e[j % len(e)] for j in range(8) for e in rest if j < len(e)][: args.fit_frames]
    z = np.load(ROOT / f"results/token_study/base_32x{args.samples}.npz")
    assert z["frames"].tolist()[: args.frames] == study, "token_study baseline was computed on other frames"
    base = z["robot"][: args.frames]
    t0 = time.time()

    embs, texts = [], []
    for i in fit_set:
        imgs, ids = prepare(items[i][0])
        embs.append(ref.patch_embed(torch.from_numpy(np.stack(imgs))))
        texts.append(ref.text(ids))
    vmaps, vouts, toks = fit_siglip(ref, embs, vlins, vcuts, args.ridge, t0)
    del embs
    frames = [(torch.cat([a, b]), torch.arange(len(a) + len(b)).float()) for a, b in zip(toks, texts)]
    print(f"fit set: {len(frames)} frames, {sum(len(h) for h, _ in frames)} tokens ({time.time() - t0:.0f} s)", flush=True)
    maps, outs = fit_teacher(ref, frames, lins, cuts, args.ridge, t0) if lins or cuts else ({}, {})
    smaps = {}
    if prns:
        teacher = Teacher(ref, frames, max(max(span(s.split(":")[0])) for s in prns), t0)
        smaps = {s: fit_sequential(ref, frames, teacher, span(s.split(":")[0]), int(s.split(":")[1]), args.ridge, t0)
                 for s in prns}
        del teacher
    del frames, toks

    cands = {v: [] for v in specs}
    for n, i in enumerate(study):
        imgs, ids = prepare(items[i][0])
        x0 = torch.from_numpy(np.random.default_rng((777, i)).standard_normal((args.samples, 15, 32), dtype=np.float32))
        emb, txt = ref.patch_embed(torch.from_numpy(np.stack(imgs))), ref.text(ids)
        pos = torch.arange(IMG_TOKENS + len(ids)).float()
        vis: dict = {}
        for v, s in specs.items():
            key = (s.get("vlin"), s.get("vcut"))
            if key not in vis:
                c = int(s["vcut"]) if "vcut" in s else None
                vis[key] = run_siglip(ref, emb, {j: vmaps[j] for j in span(s["vlin"])} if "vlin" in s else {}, c, vouts.get(c))
            use = {j: maps[j] for j in span(s["lin"])} if "lin" in s else smaps[s["prn"]] if "prn" in s else {}
            c = int(s.get("cut", s.get("skip", -1)))
            kv = run_prefix(ref, torch.cat([vis[key], txt]), pos, use, c if c >= 0 else None, outs.get(c) if "cut" in s else None)
            cands[v].append(codec.actions(ref.denoise(kv, len(ids), x0).numpy()))
        if n % 8 == 7:
            print(f"frame {n + 1}/{len(study)} ({time.time() - t0:.0f} s)", flush=True)
    sigma = seed_std(base)
    res = {}
    print(f"{'variant':32s} relL2(med/p90)  energy(mean/p95)  shift(max dim)  spread")
    for v in specs:
        c = np.stack(cands[v]).astype(np.float32)
        a, b = c[:, :, :EXEC], base[:, :, :EXEC]
        rel = np.sqrt(((a - b) ** 2).sum((1, 2, 3)) / (b**2).sum((1, 2, 3)))
        pf = per_frame(base, c, sigma, paired=True)
        r = {"rel_l2_median": float(np.median(rel)), "rel_l2_p90": float(np.quantile(rel, 0.9)),
             "energy_mean": float(pf["energy"].mean()), "energy_p95": float(np.quantile(pf["energy"], 0.95)),
             "shift_max": float(np.abs(pf["shift"].mean(0)).max()),
             "spread_ratio": float(pf["spread_c"].sum() / pf["spread_r"].sum()), "frames": len(study),
             "samples": args.samples, "fit_frames": len(fit_set), "ridge": args.ridge}
        res[v] = r
        print(f"{v:32s} {r['rel_l2_median']:.3f}/{r['rel_l2_p90']:.3f}     {r['energy_mean']:.3f}/{r['energy_p95']:.3f}"
              f"        {r['shift_max']:.3f}        {r['spread_ratio']:.3f}", flush=True)
    path = ROOT / f"results/linear_study/{args.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **res}, indent=1))
    print(f"-> {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
