"""Distillation pieces shared by pi05_train/train_distill.py: LoRA adapters on the frozen policy, layer-pruned
students, several training-frame directories with their teacher caches, and export to the converter's checkpoint
format (what the engine, the fast lane, scripts/calibrate_quant.py and scripts/r1_sample.py --model load).

  lora_targets(model, towers, skip)     names of the linears an adapter covers (layers that only project K/V: k, v)
  LoRA(model, targets, rank, alpha)     A [r, in] (Kaiming), B [out, r] (zero) per target; install() hooks them into
                                        Pi05Torch.lin; merged(w) = W + (alpha / r) B A in fp32
  student_weights(w, keep_text, keep_vit), student_config(cfg, ...)
                                        teacher layers keep[j] become student layer j (Gemma and the action expert
                                        share keep_text: expert layer i reads prefix layer i's K/V)
  export_checkpoint(src, weights, cfg, out, note)
                                        bf16 safetensors shards + index + config, the tokenizer and norm stats copied
  TrainSet(dirs, model_dir), CacheSet(dirs, frames, model_dir)
                                        DroidTrainFrames over several directories (meta "n" stays global) and their
                                        TeacherCache directories in the same order
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import re
import shutil

import torch

PREFIX_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
SIGLIP_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1",
                  "mlp.fc2")
LAYER_RE = re.compile(r"(prefix_lm\.layers|expert\.layers|vision_tower\.vision_model\.encoder\.layers)\.(\d+)\.(.*)")


def lora_targets(model, towers: tuple[str, ...] | list[str], skip: int = 0,
                 kv_only: frozenset[int] = frozenset()) -> list[str]:
    """Linear names (without .weight) for the towers in prefix, expert, siglip, kv. Prefix layers that only project K/V
    (depth=skip:N | kv:A.B.C and the last layer) get adapters on k and v only: nothing else of theirs is computed.
    kv (2026-12-17, SwiftKV-style, arXiv 2410.03960): only those layers' k and v, so every full layer keeps its weights
    (and its quantisation artifact's codes); with rank 256 the adapter spans each 256-row projection."""
    out = []
    only = kv_only | frozenset(range(model.L - 1 - skip, model.L))
    for tower in towers:
        if tower == "prefix":
            for i in range(model.L):
                names = PREFIX_LINEARS if i not in only else ("self_attn.k_proj", "self_attn.v_proj")
                out += [f"prefix_lm.layers.{i}.{s}" for s in names]
        elif tower == "expert":
            out += [f"expert.layers.{i}.{s}" for i in range(model.L) for s in PREFIX_LINEARS]
        elif tower == "siglip":
            out += [f"vision_tower.vision_model.encoder.layers.{i}.{s}" for i in range(model.VL) for s in SIGLIP_LINEARS]
        elif tower == "kv":
            out += [f"prefix_lm.layers.{i}.self_attn.{s}_proj" for i in sorted(only) for s in "kv"]
        elif tower == "prefix_attn":
            for i in range(model.L):
                names = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj") \
                    if i not in only else ("self_attn.k_proj", "self_attn.v_proj")
                out += [f"prefix_lm.layers.{i}.{s}" for s in names]
        elif tower == "expert_attn":
            out += [f"expert.layers.{i}.self_attn.{s}_proj" for i in range(model.L) for s in "qkvo"]
        else:
            raise ValueError(f"unknown tower {tower!r} (prefix, expert, siglip, kv, prefix_attn, expert_attn)")
    return out


class LoRA:
    def __init__(self, model, targets: list[str], rank: int = 32, alpha: float | None = None, seed: int = 0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        self.scale = self.alpha / rank
        self.ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name in targets:
            out_f, in_f = model.w[name + ".weight"].shape
            bound = 1.0 / math.sqrt(in_f)  # kaiming_uniform_(a=sqrt(5)), as torch.nn.Linear and peft
            a = (torch.rand(rank, in_f, generator=g) * 2 - 1).mul_(bound).to(model.device).requires_grad_(True)
            b = torch.zeros(out_f, rank, device=model.device, requires_grad=True)
            self.ab[name] = (a, b)

    def install(self, model) -> None:
        model.lora = {n: (a, b, self.scale) for n, (a, b) in self.ab.items()}

    def parameters(self) -> list[torch.Tensor]:
        return [t for ab in self.ab.values() for t in ab]

    def num_params(self) -> int:
        return sum(t.numel() for t in self.parameters())

    def state_dict(self) -> dict:
        return {"rank": self.rank, "alpha": self.alpha,
                "ab": {n: (a.detach().cpu(), b.detach().cpu()) for n, (a, b) in self.ab.items()}}

    @classmethod
    def from_state(cls, model, state: dict) -> "LoRA":
        self = cls.__new__(cls)
        self.rank, self.alpha = state["rank"], state["alpha"]
        self.scale = self.alpha / self.rank
        self.ab = {n: (a.to(model.device).requires_grad_(True), b.to(model.device).requires_grad_(True))
                   for n, (a, b) in state["ab"].items()}
        return self

    @torch.no_grad()
    def merged(self, w: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """w with every adapted weight replaced by W + s B A (computed in fp32, returned in W's dtype)."""
        out = dict(w)
        for n, (a, b) in self.ab.items():
            W = w[n + ".weight"]
            out[n + ".weight"] = (W.float() + self.scale * (b.float() @ a.float()).to(W.device)).to(W.dtype)
        return out


def student_weights(w: dict[str, torch.Tensor], keep_text: list[int], keep_vit: list[int]) -> dict[str, torch.Tensor]:
    """Teacher layer keep[j] -> student layer j for Gemma, the action expert (both keep_text) and SigLIP (keep_vit);
    every other tensor as it is."""
    out = {}
    for k, v in w.items():
        m = LAYER_RE.fullmatch(k)
        if m is None:
            out[k] = v
            continue
        keep = keep_vit if m.group(1).startswith("vision") else keep_text
        i = int(m.group(2))
        if i in keep:
            out[f"{m.group(1)}.{keep.index(i)}.{m.group(3)}"] = v
    return out


def student_config(cfg: dict, keep_text: list[int], keep_vit: list[int], note: dict | None = None) -> dict:
    c = copy.deepcopy(cfg)
    c["text_config"]["num_hidden_layers"] = len(keep_text)
    c["action_expert_config"]["num_hidden_layers"] = len(keep_text)
    c["vision_config"]["num_hidden_layers"] = len(keep_vit)
    c["distilled"] = {**(note or {}), "keep_text": list(keep_text), "keep_vit": list(keep_vit)}
    return c


DOWN_RE = re.compile(r"prefix_lm\.layers\.(\d+)\.mlp\.down_proj")


@torch.no_grad()
def ffn_stats(model, frames, run=None, layers=None, covariance: bool = False) -> dict[int, dict]:
    """Statistics of the Gemma MLPs' down_proj input a = gelu(gate x) * up x over every prefix row of `frames`
    (DroidEvalFrames or training items, one frame per pass so no padding rows), per prefix layer (teacher indices) in
    `layers` (default: all; the K/V-only last layer runs no MLP and gets no entry): {"abs": E|a| [W], "rows": n} and,
    with covariance, "cov": E[a a^T] [W, W] (fp32, on the model's device). run(model, item): one prefix pass over a
    frame (default: pack_prefix and model.prefix with all image tokens)."""
    from pi05_train.data import collate
    from pi05_train.model import pack_prefix

    st: dict[int, dict] = {}
    orig = model.lin

    def lin(x, name, bias=False):
        m = DOWN_RE.fullmatch(name)
        if m and (layers is None or int(m.group(1)) in layers):
            a = x.reshape(-1, x.shape[-1]).float()
            d = st.setdefault(int(m.group(1)), {"abs": 0, "rows": 0})
            d["abs"] = d["abs"] + a.abs().sum(dim=0)
            d["rows"] += a.shape[0]
            if covariance:
                if "cov" not in d:
                    d["cov"] = torch.zeros(a.shape[1], a.shape[1], device=a.device)
                d["cov"].addmm_(a.T, a)
        return orig(x, name, bias)

    def full_prefix(m, item):
        imgs, ids, _ = collate([item])
        h, pos, valid, _ = pack_prefix(m, imgs.to(m.device), ids)
        m.prefix(h, pos, valid)

    model.lin = lin  # the instance attribute shadows the method for these passes
    try:
        for item in frames:
            (run or full_prefix)(model, item)
    finally:
        del model.lin
    for d in st.values():
        d["abs"] = d["abs"] / d["rows"]
        if covariance:
            d["cov"] /= d["rows"]
    return st


@torch.no_grad()
def ffn_importance(model, frames, run=None, stats: dict | None = None) -> dict[int, torch.Tensor]:
    """Gemma MLP channel importance per prefix layer (teacher indices), for width pruning (SPAR, arXiv 2610.26487, prunes
    pi0.5's Gemma FFN width and recovers by fine-tuning): mean |gelu(gate x) * up x| (ffn_stats over `frames`, or the
    given stats) times the norm of the channel's down_proj column, i.e. the output each channel adds on average."""
    st = stats if stats is not None else ffn_stats(model, frames, run)
    return {i: d["abs"].cpu() * model.w[f"prefix_lm.layers.{i}.mlp.down_proj.weight"].float().norm(dim=0).cpu()
            for i, d in st.items()}


@torch.no_grad()
def ffn_ls_down(w_down: torch.Tensor, cov: torch.Tensor, keep: torch.Tensor, damp: float = 1.0) -> torch.Tensor:
    """down_proj columns for the kept channels, refit to reproduce the full MLP's output on the statistics' rows while
    staying near the original columns: argmin E||W a - W' a_K||^2 + lam ||W' - W[:, K]||^2 with lam = damp x
    mean(diag S[K, K]) and S = E[a a^T], i.e. W' = (W S[:, K] + lam W[:, K]) (S[K, K] + lam I)^-1, solved in fp64.
    Returns [out, len(keep)] in fp32. damp 0 is plain least squares (W itself when every channel is kept); a large damp
    gives back the plain pruned columns. A CPU probe (results/REPORT.md, "Gemma MLP width") found plain least squares
    on 48 frames worse than no refit on held-out frames (it overfits), and damp 1 9-26% better per layer at 8,192
    channels."""
    k = keep.to(cov.device)
    s_kk = cov[k][:, k].double()
    lam = damp * float(s_kk.diagonal().mean())
    w = w_down.to(cov.device).double()
    rhs = w @ cov[:, k].double() + lam * w[:, k]  # [out, K]
    eye = torch.eye(len(k), dtype=torch.float64, device=cov.device)
    return torch.linalg.solve(s_kk + lam * eye, rhs.T).T.float()


def ffn_keep_indices(importance: dict[int, torch.Tensor], layers: list[int], n_keep: int,
                     width: int) -> dict[int, torch.Tensor]:
    """For each teacher layer in `layers`: its n_keep most important MLP channels, sorted; a layer without statistics
    (the K/V-only last one, whose MLP never runs) keeps its first n_keep."""
    if not 0 < n_keep <= width:
        raise ValueError(f"--ffn-keep {n_keep} must be in 1..{width}")
    out = {}
    for t in layers:
        imp = importance.get(t)
        out[t] = (torch.arange(n_keep) if imp is None else torch.topk(imp, n_keep).indices.sort().values)
    return out


def prune_ffn(w: dict[str, torch.Tensor], keep: dict[int, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep the given MLP channels of Gemma layers (keys: layer indices of `w`): gate/up rows and down columns."""
    out = dict(w)
    for i, idx in keep.items():
        p = f"prefix_lm.layers.{i}.mlp."
        idx = idx.to(w[p + "gate_proj.weight"].device)
        out[p + "gate_proj.weight"] = w[p + "gate_proj.weight"][idx].contiguous()
        out[p + "up_proj.weight"] = w[p + "up_proj.weight"][idx].contiguous()
        out[p + "down_proj.weight"] = w[p + "down_proj.weight"][:, idx].contiguous()
    return out


def parse_keep(spec: str, n: int) -> list[int]:
    """'0,2,4' or 'every:2' (0, 2, ..., always ending with the last layer) or 'all'."""
    if spec == "all":
        return list(range(n))
    if spec.startswith("every:"):
        k = int(spec.split(":")[1])
        keep = list(range(0, n, k))
        if keep[-1] != n - 1:
            keep.append(n - 1)
        return keep
    keep = sorted({int(x) for x in spec.split(",") if x})
    if not keep or keep[0] < 0 or keep[-1] >= n:
        raise ValueError(f"layer list {spec!r} out of range for {n} layers")
    return keep


def export_checkpoint(src_dir: str | pathlib.Path, weights: dict[str, torch.Tensor], cfg: dict,
                      out_dir: str | pathlib.Path, note: dict | None = None, shard_bytes: int = 2 << 30) -> None:
    """A checkpoint directory in the converter's layout: model-0000k-of-0000n.safetensors (bf16), the index,
    config.json (cfg plus a "distilled" note) and every other file of src_dir (tokenizer, norm stats) copied."""
    from safetensors.torch import save_file

    src, out = pathlib.Path(src_dir), pathlib.Path(out_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json",
                                                                                   "model.safetensors.index.json"):
            shutil.copy2(f, tmp / f.name)
    shards, cur, size = [], {}, 0
    for k in sorted(weights):
        t = weights[k].detach().to("cpu", torch.bfloat16).contiguous()
        if cur and size + t.numel() * 2 > shard_bytes:
            shards.append(cur)
            cur, size = {}, 0
        cur[k] = t
        size += t.numel() * 2
    if cur:
        shards.append(cur)
    weight_map, total = {}, 0
    for j, sh in enumerate(shards):
        name = f"model-{j + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, str(tmp / name), metadata={"format": "pt"})
        for k, t in sh.items():
            weight_map[k] = name
            total += t.numel() * 2
    (tmp / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    c = copy.deepcopy(cfg)
    if note:
        c["distilled"] = {**c.get("distilled", {}), **note}
    (tmp / "config.json").write_text(json.dumps(c, indent=1))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)


class TrainSet(torch.utils.data.Dataset):
    """Training frames (pi05_train.data.train_frames: DROID or LIBERO shards) over several directories, in order;
    items keep their meta with "n" global."""

    def __init__(self, dirs: list[str], model_dir):
        from pi05_train.data import train_frames

        self.sets = [train_frames(d, model_dir) for d in dirs]  # DROID or LIBERO shards
        self.offsets = [0]
        for s in self.sets:
            self.offsets.append(self.offsets[-1] + len(s))

    def __len__(self) -> int:
        return self.offsets[-1]

    def locate(self, n: int) -> tuple[int, int]:
        for k in range(len(self.sets)):
            if n < self.offsets[k + 1]:
                return k, n - self.offsets[k]
        raise IndexError(n)

    def __getitem__(self, n: int):
        k, i = self.locate(n)
        imgs, ids, meta = self.sets[k][i]
        return imgs, ids, {**meta, "n": n}


class CacheSet:
    """TeacherCache per TrainSet directory (same order); trajectory() takes TrainSet's global indices. A cache with
    fewer frames than its directory limits that directory to its first frames (usable_indices)."""

    def __init__(self, dirs: list[str], frames: TrainSet, model_dir=None):
        from pi05_train.teacher_cache import TeacherCache

        if len(dirs) != len(frames.sets):
            raise ValueError(f"{len(dirs)} teacher caches for {len(frames.sets)} training directories")
        self.caches = [TeacherCache(d, s, model_dir) for d, s in zip(dirs, frames.sets)]
        c0 = self.caches[0]
        for c in self.caches[1:]:
            if (c.samples, c.times, c.steps, c.horizon, c.action_dim) != (c0.samples, c0.times, c0.steps, c0.horizon,
                                                                           c0.action_dim):
                raise ValueError(f"{c.path}: other samples or schedule than {c0.path}")
        self.samples, self.times, self.steps = c0.samples, c0.times, c0.steps
        self.trainset = frames

    def usable_indices(self) -> list[int]:
        out = []
        for k, c in enumerate(self.caches):
            out += range(self.trainset.offsets[k], self.trainset.offsets[k] + c.frames)
        return out

    def trajectory(self, ns) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loc = [self.trainset.locate(int(n)) for n in ns]
        parts = [self.caches[k].trajectory([i]) for k, i in loc]
        return tuple(torch.cat([p[j] for p in parts]) for j in range(3))

    def final(self, ns) -> torch.Tensor:
        return self.trajectory(ns)[2]
