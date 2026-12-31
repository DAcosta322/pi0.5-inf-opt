"""Quantisation artifacts: recipes, the exact transforms behind them, storage, and swapping them into a loaded model.

Artifact <name> in results/quant/ (written by scripts/calibrate_quant.py):
  <name>.json         recipe (transforms, per-class weight formats and methods, activation formats), the checkpoint,
                      calibration metadata, per-tensor errors, and the digest (sha256 of the safetensors file + recipe)
  <name>.safetensors  per quantised model parameter P: "P.codes", "P.scales" [, "P.bias" for bias-corrected layers]
Transformed but unquantised tensors (norm folding, the Hadamard rotation of the prefix residual stream) are recomputed
from the checkpoint in fp64 when the artifact is activated, so an artifact stays near one byte per quantised weight.

activate(model, name) copies the artifact's tensors into the model's parameters in place (CUDA graphs keep pointing
at the same storage), keeps the originals on the host to restore bf16, refreshes the fast lanes' cached norm weights
and installs the recipe's activation fake-quant hooks (forward pre-hooks on the prefix and SigLIP MLP linears, so
graphs captured while the artifact is active contain them). Fast lanes call it through LossyConfig.weights.
The vLLM request path (LLM.encode) is not supported with an active artifact: its compiled graphs ignore the hooks.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
from collections.abc import Iterator

import torch

from pi05_vllm.quant_fold import (fold_prefix_norms, fold_siglip_norms, hadamard_signs, rotate_cols,
                                  rotate_prefix_layers, rotate_rows)
from pi05_vllm.quant_formats import FORMATS, act_fake_quant, decode

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUANT_DIR = pathlib.Path(os.environ.get("PI05_QUANT_DIR", ROOT / "results" / "quant"))
VT = "vision_tower.vision_model."

# Quantisation target classes -> module path templates ({i}: layer index; ranges come from the model config).
CLASSES = {
    "prefix_mlp_in": ("prefix_lm.layers.{i}.mlp.gate_up_proj",),
    "prefix_mlp_out": ("prefix_lm.layers.{i}.mlp.down_proj",),
    "siglip_fc1": (VT + "encoder.layers.{i}.mlp.fc1",),
    "siglip_fc2": (VT + "encoder.layers.{i}.mlp.fc2",),
    "expert_mlp_in": ("expert.layers.{i}.mlp.gate_up_proj",),
    "expert_mlp_out": ("expert.layers.{i}.mlp.down_proj",),
    "expert_attn": ("expert.layers.{i}.self_attn.qkv_proj", "expert.layers.{i}.self_attn.o_proj"),
    "siglip_qkv": (VT + "encoder.layers.{i}.self_attn.qkv_proj",),
    "siglip_out": (VT + "encoder.layers.{i}.self_attn.out_proj",),
    "mm_proj": ("multi_modal_projector",),
    "prefix_qkv": ("prefix_lm.layers.{i}.self_attn.qkv_proj",),
    "prefix_o": ("prefix_lm.layers.{i}.self_attn.o_proj",),
}
MLP_CLASSES = ("prefix_mlp_in", "prefix_mlp_out", "siglip_fc1", "siglip_fc2", "expert_mlp_in", "expert_mlp_out")
ACT_CLASSES = ("prefix_mlp_in", "prefix_mlp_out", "siglip_fc1", "siglip_fc2")  # module calls in every path
HOOK_CLASSES = ACT_CLASSES + ("siglip_qkv", "siglip_out", "mm_proj", "prefix_qkv", "prefix_o")  # activation quantisation and W8A8 kernels wired (kernel_ops, hooks)

FOLD_ROTATE = {"fold_prefix": True, "fold_siglip": True, "rotate_seed": 0}
_Q2 = {"prefix_mlp_in": ("nvfp4", "gptq"), "siglip_fc1": ("nvfp4", "gptq"), "prefix_mlp_out": ("fp8_channel", "rtn"),
       "siglip_fc2": ("fp8_channel", "rtn"), "expert_mlp_in": ("fp8_channel", "rtn"),
       "expert_mlp_out": ("fp8_channel", "rtn")}
# The plan's precision maps (Q1-Q3) and anchors. Attention projections stay bf16 except in the must-fail anchor.
RECIPES = {
    "q1": {"transforms": {}, "weights": {c: ("fp8_channel", "rtn") for c in MLP_CLASSES}, "act": {}},
    "q2": {"transforms": {}, "weights": _Q2, "act": {}},
    "q2r": {"transforms": FOLD_ROTATE, "weights": _Q2, "act": {}},
    "q2ra": {"transforms": FOLD_ROTATE, "weights": _Q2,
             "act": {"prefix_mlp_in": "nvfp4", "siglip_fc1": "nvfp4", "prefix_mlp_out": "fp8_token",
                     "siglip_fc2": "fp8_token"}},
    "q3r": {"transforms": FOLD_ROTATE,
            "weights": {"prefix_mlp_in": ("nvfp4", "gptq"), "prefix_mlp_out": ("nvfp4", "gptq"),
                        "siglip_fc1": ("nvfp4", "gptq"), "siglip_fc2": ("nvfp4", "gptq"),
                        "expert_mlp_in": ("int4_g128", "gptq"), "expert_mlp_out": ("int4_g128", "gptq")},
            "act": {}},
    # q1a / q3ra: the activation quantisation of the real kernels (W8A8 FP8, W4A4 NVFP4) on the prefix and SigLIP
    # MLPs; the expert (15 rows, weight streaming) stays weight-only. Weight codes shared with q1 / q3r.
    "q1a": {"transforms": {}, "weights": {c: ("fp8_channel", "rtn") for c in MLP_CLASSES},
            "act": {c: "fp8_token" for c in ACT_CLASSES}},
    "rtn4e": {"transforms": {}, "weights": {c: ("int4_g128", "rtn") for c in
                                            ("expert_mlp_in", "expert_mlp_out", "expert_attn")}, "act": {}},
    # q1b: q1a plus E4M3 row-scaled expert attention projections (weight-only, 15 rows: the expert streams ~22 MB per
    # layer with q1a, 17 MB with q1b). Derived from q1a on the CPU (scripts/derive_artifact.py): the same codes and
    # bias corrections for q1a's classes, round-to-nearest for the bias-free projections.
    "q1b": {"transforms": {}, "weights": {c: ("fp8_channel", "rtn") for c in MLP_CLASSES + ("expert_attn",)},
            "act": {c: "fp8_token" for c in ACT_CLASSES}},
    # q1v: q1a plus W8A8 FP8 SigLIP qkv projections (E4M3 row-scaled weights by round-to-nearest, the checkpoint's
    # bias kept: no bias correction; per-token activations), so the Triton SigLIP runs qkv on the fp8 GEMM (12 against
    # 22 us per layer at 512 rows). Derived from q1a on the CPU (scripts/derive_artifact.py --keep-bias).
    "q1v": {"transforms": {}, "weights": {c: ("fp8_channel", "rtn") for c in MLP_CLASSES + ("siglip_qkv",)},
            "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)}},
    # q1p: q1v plus W8A8 FP8 prefix qkv projections (bias-free, round to nearest; 8.4 against 21 us per layer at 176 rows).
    # The first FP8 gate (a numerical one, REPORT.md "FP8 validation gate") rejected them; R1 had not scored them.
    "q1p": {"transforms": {}, "weights": {c: ("fp8_channel", "rtn") for c in MLP_CLASSES + ("siglip_qkv", "prefix_qkv")},
            "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv", "prefix_qkv")}},
    # q1vb: q1v plus E4M3 row-scaled expert attention projections (as q1b on q1a). q1v4e: q1v with every expert
    # linear (MLPs and attention projections) as int4 with group-128 scales, round to nearest (rtn4e passed R1 on
    # its own), read by the skinny split-K kernels (WFMT 2). Both derived from q1v on the CPU.
    "q1vb": {"transforms": {}, "weights": {c: ("fp8_channel", "rtn") for c in
                                           MLP_CLASSES + ("siglip_qkv", "expert_attn")},
             "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)}},
    "q1v4e": {"transforms": {},
              "weights": {**{c: ("fp8_channel", "rtn") for c in ACT_CLASSES + ("siglip_qkv",)},
                          **{c: ("int4_g128", "rtn") for c in ("expert_mlp_in", "expert_mlp_out", "expert_attn")}},
              "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)}},
}


def layer_counts(config) -> dict[str, int]:
    """Layers per target class: the last prefix layer is K/V-only (no MLP)."""
    n_text = config.text_config.num_hidden_layers
    n_vit = config.vision_config.num_hidden_layers
    n_exp = config.action_expert_config.num_hidden_layers
    return {"prefix_mlp_in": n_text - 1, "prefix_mlp_out": n_text - 1, "siglip_fc1": n_vit, "siglip_fc2": n_vit,
            "expert_mlp_in": n_exp, "expert_mlp_out": n_exp, "expert_attn": n_exp, "siglip_qkv": n_vit,
            "siglip_out": n_vit, "mm_proj": 1, "prefix_qkv": n_text, "prefix_o": n_text - 1}


def target_modules(config, classes) -> list[tuple[str, str]]:
    """[(class, module path)] for the given classes, in model order."""
    counts = layer_counts(config)
    return [(c, t.format(i=i)) for c in classes for i in range(counts[c]) for t in CLASSES[c]]


# ----------------------------------------------------------------------------------------------- checkpoint access
def project_path(path: str | os.PathLike) -> pathlib.Path:
    """A path saved in an artifact, in this project: as saved if it exists, else its part from the first checkpoints/,
    results/ or data/ on under this project's root. Artifacts store absolute paths, and the project lives at
    /users/.../pi0.5 on the old Slurm node and at /root/pi0.5 in Modal's containers (scripts/modal_app.py)."""
    def exists(q: pathlib.Path) -> bool:  # an unreadable path (/root outside a container) counts as missing
        try:
            return q.exists()
        except OSError:
            return False

    p = pathlib.Path(path)
    if not p.is_absolute() or exists(p):
        return p
    for i, part in enumerate(p.parts):
        if part in ("checkpoints", "results", "data"):
            q = ROOT.joinpath(*p.parts[i:])
            if exists(q):
                return q
    return p


class CheckpointReader:
    def __init__(self, ckpt_dir: str | os.PathLike):
        from safetensors import safe_open

        self.dir = project_path(ckpt_dir)
        index_path = self.dir / "model.safetensors.index.json"
        single_path = self.dir / "model.safetensors"
        if index_path.exists():
            self.map = json.loads(index_path.read_text())["weight_map"]
            self._files = {f: safe_open(str(self.dir / f), "pt") for f in set(self.map.values())}
        elif single_path.exists():
            handle = safe_open(str(single_path), "pt")
            self.map = {k: "model.safetensors" for k in handle.keys()}
            self._files = {"model.safetensors": handle}
        else:
            raise FileNotFoundError(f"no model.safetensors.index.json or model.safetensors in {self.dir}")

    def __contains__(self, name: str) -> bool:
        return name in self.map

    def get(self, name: str, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return self._files[self.map[name]].get_tensor(name).to(dtype)

    def close(self) -> None:
        self._files.clear()

    def __enter__(self) -> "CheckpointReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


_FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}


def fused_checkpoint_tensor(reader: CheckpointReader, pname: str, dtype=torch.float32) -> torch.Tensor:
    """A model parameter assembled from the checkpoint (qkv_proj / gate_up_proj concatenate their parts)."""
    for fused, parts in _FUSED.items():
        if f".{fused}." in pname:
            return torch.cat([reader.get(pname.replace(f".{fused}.", f".{p}."), dtype) for p in parts])
    return reader.get(pname, dtype)


def _fuse(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint names -> model parameter names (q/k/v -> qkv_proj, gate/up -> gate_up_proj, in that row order)."""
    out = dict(sd)
    for fused, parts in _FUSED.items():
        for key in [k for k in sd if f".{parts[0]}." in k]:
            names = [key.replace(f".{parts[0]}.", f".{p}.") for p in parts]
            if all(n in out for n in names):
                out[key.replace(f".{parts[0]}.", f".{fused}.")] = torch.cat([out.pop(n) for n in names])
    return out


def transform_tensors(reader: CheckpointReader, transforms: dict, num_text_layers: int,
                      num_vit_layers: int) -> Iterator[tuple[str, torch.Tensor]]:
    """Every tensor the transforms change, as (model parameter name, fp64 tensor), one layer at a time. The text
    embedding table comes out already rounded to bf16 (in fp64 it would need 4 GB)."""
    fold_p, fold_s = transforms.get("fold_prefix", False), transforms.get("fold_siglip", False)
    seed = transforms.get("rotate_seed")
    if seed is not None and not fold_p:
        raise ValueError("the rotation needs fold_prefix (norm gains do not commute with it)")
    if fold_s:
        for i in range(num_vit_layers):
            p = f"{VT}encoder.layers.{i}."
            names = [p + f"{ln}.{t}" for ln in ("layer_norm1", "layer_norm2") for t in ("weight", "bias")]
            names += [f"{p}self_attn.{n}.{t}" for n in ("q_proj", "k_proj", "v_proj") for t in ("weight", "bias")]
            names += [p + f"mlp.fc1.{t}" for t in ("weight", "bias")]
            sd = {n: reader.get(n) for n in names}
            yield from _fuse(fold_siglip_norms(sd, torch.float64)).items()
    if fold_s or seed is not None:
        names = ["multi_modal_projector.weight", "multi_modal_projector.bias"]
        if fold_s:
            names += [VT + "post_layernorm.weight", VT + "post_layernorm.bias"]
        sd = {n: reader.get(n) for n in names}
        if fold_s:
            sd = fold_siglip_norms(sd, torch.float64)
        if seed is not None:  # the projector writes the residual stream: rotate its outputs (after the fold)
            signs = hadamard_signs(sd["multi_modal_projector.weight"].shape[0], seed)
            sd["multi_modal_projector.weight"] = rotate_cols(sd["multi_modal_projector.weight"], signs)
            sd["multi_modal_projector.bias"] = rotate_cols(sd["multi_modal_projector.bias"], signs)
            yield "prefix_lm.embed_tokens.weight", _rotate_embedding(reader, signs)
        yield from sd.items()
    if fold_p or seed is not None:
        signs = hadamard_signs(reader.get("multi_modal_projector.weight").shape[0], seed) if seed is not None else None
        for i in range(num_text_layers):
            p = f"prefix_lm.layers.{i}."
            kv_only = i == num_text_layers - 1  # the model holds only input_layernorm + qkv for the last layer
            names = [p + "input_layernorm.weight"] + [f"{p}self_attn.{n}.weight" for n in ("q_proj", "k_proj", "v_proj")]
            if not kv_only:
                names += [p + "post_attention_layernorm.weight", p + "self_attn.o_proj.weight"]
                names += [f"{p}mlp.{n}.weight" for n in ("gate_proj", "up_proj", "down_proj")]
            sd = {n: reader.get(n) for n in names}
            if fold_p:
                sd = fold_prefix_norms(sd, torch.float64)
            if signs is not None:
                sd = rotate_prefix_layers(sd, signs, torch.float64)
            yield from _fuse(sd).items()


def _rotate_embedding(reader: CheckpointReader, signs: torch.Tensor) -> torch.Tensor:
    emb = reader.get("prefix_lm.embed_tokens.weight", torch.bfloat16)
    return torch.cat([rotate_rows(emb[i : i + 8192].to(torch.float64), signs).to(torch.bfloat16)
                      for i in range(0, emb.shape[0], 8192)])


# ----------------------------------------------------------------------------------------------- artifacts
def artifact_paths(name: str) -> tuple[pathlib.Path, pathlib.Path]:
    return QUANT_DIR / f"{name}.json", QUANT_DIR / f"{name}.safetensors"


def read_meta(name: str) -> dict:
    meta_path, _ = artifact_paths(name)
    if not meta_path.exists():
        raise FileNotFoundError(f"quantisation artifact {name!r} not found ({meta_path}); run scripts/calibrate_quant.py")
    return json.loads(meta_path.read_text())


def artifact_digest(name: str) -> str:
    return read_meta(name)["digest"]


def save_artifact(name: str, recipe: dict, checkpoint: str, tensors: dict[str, dict], extra: dict,
                  same_codes_as: str | None = None) -> dict:
    """tensors: {model param name: {"codes", "scales", "format", "method", ["bias"], ["bias_name"], ...stats}}.
    same_codes_as: an artifact written in this run with identical tensors (hard-linked instead of rewritten)."""
    from safetensors.torch import save_file

    QUANT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path, st_path = artifact_paths(name)
    blobs, info = {}, {}
    for pname, t in tensors.items():
        if same_codes_as is None:
            blobs[pname + ".codes"] = t["codes"].contiguous().cpu()
            blobs[pname + ".scales"] = t["scales"].float().contiguous().cpu()
        entry = {k: v for k, v in t.items() if k not in ("codes", "scales", "bias")}
        if t.get("bias") is not None:
            if same_codes_as is None:
                blobs[pname + ".bias"] = t["bias"].contiguous().cpu()
            entry["bias_name"] = t["bias_name"]
        info[pname] = entry
    tmp = st_path.with_suffix(".tmp.safetensors")
    tmp.unlink(missing_ok=True)
    if same_codes_as is None:
        save_file(blobs, str(tmp))
    else:
        os.link(artifact_paths(same_codes_as)[1], tmp)
    h = hashlib.sha256()
    with tmp.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    h.update(json.dumps(recipe, sort_keys=True).encode())
    meta = {"name": name, "recipe": recipe, "checkpoint": str(checkpoint), "tensors": info, **extra,
            "digest": h.hexdigest()[:12]}
    os.replace(tmp, st_path)
    meta_tmp = meta_path.with_suffix(".tmp.json")
    meta_tmp.write_text(json.dumps(meta, indent=1))
    os.replace(meta_tmp, meta_path)
    return meta


def artifact_tensors(name: str, config) -> tuple[dict, dict[str, torch.Tensor]]:
    """(meta, {model param name: bf16 CPU tensor}) for every parameter the artifact changes."""
    from safetensors import safe_open

    meta = read_meta(name)
    reader = CheckpointReader(meta["checkpoint"])
    out = {k: v.to(torch.bfloat16) for k, v in transform_tensors(
        reader, meta["recipe"]["transforms"], config.text_config.num_hidden_layers,
        config.vision_config.num_hidden_layers)}
    _, st_path = artifact_paths(name)
    with safe_open(str(st_path), "pt") as f:
        for pname, info in meta["tensors"].items():
            out[pname] = decode(f.get_tensor(pname + ".codes"), f.get_tensor(pname + ".scales"), info["format"])
            if "bias_name" in info:
                out[info["bias_name"]] = f.get_tensor(pname + ".bias").to(torch.bfloat16)
    return meta, out


# ----------------------------------------------------------------------------------------------- swapping
def _state(model) -> dict:
    st = model.__dict__.get("_pi05_weight_state")
    if st is None:
        st = model.__dict__["_pi05_weight_state"] = {"active": "bf16", "orig": {}, "hooks": [], "cache": None}
    return st


def active_weights(model) -> str:
    st = model.__dict__.get("_pi05_weight_state")
    return "bf16" if st is None else st["active"]


@torch.no_grad()
def apply_tensors(model, label: str, tensors: dict[str, torch.Tensor] | Iterator[tuple[str, torch.Tensor]],
                  act: dict[str, str] | None = None) -> None:
    """Restore bf16, then copy `tensors` into the parameters and install activation fake-quant hooks."""
    restore(model)
    st = _state(model)
    params = dict(model.named_parameters())
    items = tensors.items() if isinstance(tensors, dict) else tensors
    for pname, t in items:
        p = params.get(pname)
        if p is None:
            raise KeyError(f"{label}: no model parameter {pname!r}")
        rows = min(p.shape[0], t.shape[0])  # the vocab embedding is padded in the model
        if t.shape[1:] != p.shape[1:] or (rows != t.shape[0]):
            raise ValueError(f"{label}: {pname} has shape {tuple(t.shape)}, the parameter {tuple(p.shape)}")
        if pname not in st["orig"]:
            st["orig"][pname] = p.detach()[:rows].to("cpu", copy=True)
        p.data[:rows].copy_(t.to(device=p.device, dtype=p.dtype), non_blocking=False)
    for cls, fmt in (act or {}).items():
        if cls not in HOOK_CLASSES:
            raise ValueError(f"activation fake quantisation is wired for {HOOK_CLASSES}, not {cls!r}")
        for _, path in target_modules(model.config, [cls]):
            st["hooks"].append(model.get_submodule(path).register_forward_pre_hook(_act_hook(fmt)))
    st["active"] = label
    _refresh_lanes(model)


@torch.no_grad()
def restore(model) -> None:
    """Back to the checkpoint's weights (the originals saved by apply_tensors) and no hooks."""
    st = _state(model)
    if st["active"] == "bf16" and not st["hooks"]:
        return
    params = dict(model.named_parameters())
    for pname, t in st["orig"].items():
        params[pname].data[: t.shape[0]].copy_(t.to(params[pname].device))
    for h in st["hooks"]:
        h.remove()
    st["hooks"].clear()
    st["active"] = "bf16"
    _refresh_lanes(model)


GUARD_PARAM = "expert.action_out_proj.weight"  # in every pi0.5 checkpoint; no recipe or transform changes it


def check_checkpoint(model, meta: dict, name: str) -> None:
    """An artifact holds quantised copies of one checkpoint's weights (meta["checkpoint"]). pi0.5 checkpoints share the
    architecture (pi05_droid, pi05_libero), so activating it on a model loaded from another checkpoint would silently
    swap that checkpoint's weights in: compare a parameter no recipe changes with the artifact's checkpoint."""
    st = model.__dict__.get("_pi05_weight_state") or {"orig": {}}
    p = st["orig"].get(GUARD_PARAM)
    if p is None:
        p = dict(model.named_parameters()).get(GUARD_PARAM)
    if p is None:
        raise KeyError(f"weights={name}: the model has no {GUARD_PARAM} to check the artifact's checkpoint against")
    ck = CheckpointReader(meta["checkpoint"]).get(GUARD_PARAM, torch.float32).to(p.dtype)
    if not torch.equal(p.detach().cpu(), ck):
        raise ValueError(f"weights={name} holds weights of {meta['checkpoint']}, not of this model's checkpoint; "
                         f"calibrate an artifact for it (scripts/calibrate_quant.py --model ... --suffix ...)")


def activate(model, name: str) -> None:
    """Make `name` ("bf16" or an artifact in results/quant/) the model's weights."""
    st = _state(model)
    if st["active"] == name:
        return
    if name == "bf16":
        restore(model)
        return
    cached = st["cache"]
    if cached is None or cached[0] != name:
        check_checkpoint(model, read_meta(name), name)
        meta, tensors = artifact_tensors(name, model.config)
        st["cache"] = cached = (name, meta, tensors)  # one artifact kept decoded on the host
    _, meta, tensors = cached
    apply_tensors(model, name, tensors, meta["recipe"].get("act"))


def _act_hook(fmt: str):
    def hook(m, args):
        if getattr(m, "_pi05_kernel", None) is not None:  # a real kernel quantises this input itself
            return None
        return (act_fake_quant(args[0], fmt), *args[1:])

    return hook


# ----------------------------------------------------------------------------------------------- real kernels
def artifact_raw(name: str) -> tuple[dict, dict[str, tuple[torch.Tensor, torch.Tensor, dict]]]:
    """(meta, {param name: (codes, scales, info)}) as stored, for kernel operands (CPU tensors)."""
    from safetensors import safe_open

    meta = read_meta(name)
    _, st_path = artifact_paths(name)
    out = {}
    with safe_open(str(st_path), "pt") as f:
        for pname, info in meta["tensors"].items():
            out[pname] = (f.get_tensor(pname + ".codes"), f.get_tensor(pname + ".scales"), info)
    return meta, out


def kernel_ops(model, name: str, provider: str) -> dict[str, object]:
    """{module path: op} running the artifact's quantised prefix/SigLIP MLPs on real low-bit kernels (cached per
    (artifact, provider) on the model; captured graphs keep pointing into these operands). A class gets a kernel when
    the provider has one for its format; its recipe must then quantise activations as that kernel does (the R1 screen
    ran exactly that). The expert's MLPs (15 rows) get weight-only skinny kernels for fp8_channel / int4_g128
    (SkinnyWeight; read by both expert step paths), whatever the provider."""
    from pi05_vllm.ops.quant_linear import ACT_OF, PROVIDERS, SKINNY_WFMT, SkinnyWeight, make_op

    st = _state(model)
    cache = st.setdefault("kernel_ops", {})
    key = (name, provider)
    if key in cache:
        return cache[key]
    meta, raw = artifact_raw(name)
    recipe = meta["recipe"]
    device = next(model.parameters()).device
    ops = {}
    for pname, (codes, scales, info) in raw.items():
        cls, fmt = info["class"], info["format"]
        if cls in ("expert_mlp_in", "expert_mlp_out", "expert_attn") and fmt in SKINNY_WFMT:
            sw = SkinnyWeight.from_codes(codes, scales, fmt, device)
            if pname.endswith("self_attn.qkv_proj.weight"):  # for the split-K RoPE epilogue (PI05_SPLITK_ROPE)
                from pi05_vllm.ops.skinny_gemm import qkv_rope_permutation

                ex = model.expert
                sw.rope = sw.permuted(qkv_rope_permutation(ex.num_heads, ex.head_dim))
            ops[pname.removesuffix(".weight")] = sw
            continue
        if cls not in HOOK_CLASSES or (provider, fmt) not in PROVIDERS:
            continue
        if recipe.get("act", {}).get(cls) != ACT_OF[fmt]:
            raise ValueError(f"{name}: {cls} runs {fmt} kernels, which quantise activations as {ACT_OF[fmt]}, but "
                             f"the recipe's activations are {recipe.get('act', {}).get(cls)}: screen that recipe")
        ops[pname.removesuffix(".weight")] = make_op(provider, fmt, codes, scales, info, device)
    if not ops:
        raise ValueError(f"{name}: no tensor has a {provider} kernel")
    cache[key] = ops
    return ops


@contextlib.contextmanager
def installed_kernels(model, ops: dict[str, object]):
    """Route the given modules' forward through their kernel ops (and skip their activation fake-quant hooks) for
    the duration, e.g. while a fast lane captures its graphs; replays need nothing installed."""
    from pi05_vllm.ops.quant_linear import KernelMethod

    saved = []
    try:
        for path, op in ops.items():
            mod = model.get_submodule(path)
            saved.append((mod, mod.quant_method))
            if callable(op):  # prefix / SigLIP: the module's forward runs the kernel
                mod.quant_method = KernelMethod(op)
            mod._pi05_kernel = op  # expert: skinny_fused reads the packed weight from here
        yield
    finally:
        for mod, qm in saved:
            mod.quant_method = qm
            mod._pi05_kernel = None


def _refresh_lanes(model) -> None:
    expert = getattr(model, "expert", None)
    if expert is not None and getattr(expert, "_qkv_rope_w", None) is not None:
        expert.refresh_fused_weights()
    for lane in getattr(model, "_pi05_fastpaths", []):
        lane.refresh_weight_caches()


def recipe_formats_ok(recipe: dict, config) -> list[str]:
    """Problems with a recipe for this model (K not a multiple of a format's block, unknown classes)."""
    problems = []
    text_q = getattr(config.text_config, "num_attention_heads", 0) * getattr(config.text_config, "head_dim", 0)
    k_of = {"prefix_mlp_in": config.text_config.hidden_size, "prefix_mlp_out": config.text_config.intermediate_size,
            "siglip_fc1": config.vision_config.hidden_size, "siglip_fc2": config.vision_config.intermediate_size,
            "siglip_qkv": config.vision_config.hidden_size, "siglip_out": config.vision_config.hidden_size,
            "mm_proj": config.vision_config.hidden_size, "prefix_qkv": config.text_config.hidden_size,
            "prefix_o": text_q or config.text_config.hidden_size,
            "expert_mlp_in": config.action_expert_config.hidden_size,
            "expert_mlp_out": config.action_expert_config.intermediate_size}
    for cls, (fmt, method) in recipe["weights"].items():
        if cls not in CLASSES:
            problems.append(f"unknown class {cls}")
            continue
        if fmt not in FORMATS or method not in ("rtn", "gptq"):
            problems.append(f"{cls}: bad format/method {fmt}/{method}")
        blk = FORMATS.get(fmt)
        ks = [k_of[cls]] if cls in k_of else [config.action_expert_config.hidden_size,
                                              config.action_expert_config.num_attention_heads
                                              * config.action_expert_config.head_dim]
        if blk and any(k % blk for k in ks):
            problems.append(f"{cls}: K={ks} is not a multiple of the {fmt} block {blk}")
    return problems


RECIPES["q3ra"] = {**RECIPES["q3r"], "act": {c: "nvfp4" for c in ACT_CLASSES}}
# q2f / q2g (2026-12-17, plan stage 0f): q1a with Gemma's MLPs in W4A4 NVFP4 (GPTQ weights, dynamic NVFP4
# activations) and no fold or Hadamard rotation, which q2ra/q3ra had (MR-GPTQ, arXiv 2509.23202, finds rotation hurts
# NVFP4; FlashRT runs π0.5's MLPs in NVFP4 without it). q2f: gate_up and down; q2g: gate_up only, down stays W8A8.
# SigLIP and the expert keep q1a's FP8; derive_artifact.py adds SigLIP's FP8 qkv as for q1v (q2fv, q2gv).
RECIPES["q2f"] = {"transforms": {},
                  "weights": {**RECIPES["q1a"]["weights"], "prefix_mlp_in": ("nvfp4", "gptq"),
                              "prefix_mlp_out": ("nvfp4", "gptq")},
                  "act": {**RECIPES["q1a"]["act"], "prefix_mlp_in": "nvfp4", "prefix_mlp_out": "nvfp4"}}
RECIPES["q2g"] = {"transforms": {},
                  "weights": {**RECIPES["q1a"]["weights"], "prefix_mlp_in": ("nvfp4", "gptq")},
                  "act": {**RECIPES["q1a"]["act"], "prefix_mlp_in": "nvfp4"}}
# Jetson-targeted 4-bit recipes (2026-12-19, Jetson AGX Thor SM110 / L4 SM89 / Orin SM87 + RTX PRO 6000 SM120):
#   q4a8:   Universal W4A8 (`lin4` 4.5-bit MLPs + per-token FP8 activations, `fp8_channel` SigLIP qkv, `int4_g128`
#           expert MLPs & attention). Zero 4-bit activation error; runs natively on SM89 (L4/L40S), SM110 (Thor), SM120 (RTX).
#   q4nv:   Blackwell W4A4 NVFP4 on Gemma prefix MLPs (no rotation, as q2f) + FP8 SigLIP + `int4_g128` expert MLPs & attn.
#   q4nv_v: Same as q4nv plus NVFP4 on SigLIP fc1/fc2 (smallest weight footprint for Thor).
#   q4w16:  SM87 Orin / no-FP8 W4A16 (`int4_g128` weights + bf16/fp16 activations on Gemma MLPs, SigLIP fc1/qkv, expert).
RECIPES["q4a8"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("lin4", "rtn"),
        "prefix_mlp_out": ("lin4", "rtn"),
        "siglip_fc1": ("lin4", "rtn"),
        "siglip_fc2": ("lin4", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)},
}
# q4a8_f: FP8 SigLIP (faster & lossless on compute-bound 512x1152x4352 vision) + lin4 W4A8 Gemma prefix MLPs +
# int4_g128 expert MLPs & attention. 1.96 GB deployed weights (vs 3.12 GB A17); faster than q4a8 on L4, L40S, and RTX.
RECIPES["q4a8_f"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("lin4", "rtn"),
        "prefix_mlp_out": ("lin4", "rtn"),
        "siglip_fc1": ("fp8_channel", "rtn"),
        "siglip_fc2": ("fp8_channel", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)},
}
RECIPES["q4nv"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("nvfp4", "gptq"),
        "prefix_mlp_out": ("nvfp4", "gptq"),
        "siglip_fc1": ("fp8_channel", "rtn"),
        "siglip_fc2": ("fp8_channel", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {
        "prefix_mlp_in": "nvfp4",
        "prefix_mlp_out": "nvfp4",
        "siglip_fc1": "fp8_token",
        "siglip_fc2": "fp8_token",
        "siglip_qkv": "fp8_token",
    },
}
RECIPES["q4nv_v"] = {
    "transforms": {},
    "weights": {
        **RECIPES["q4nv"]["weights"],
        "siglip_fc1": ("nvfp4", "gptq"),
        "siglip_fc2": ("nvfp4", "gptq"),
    },
    "act": {
        **RECIPES["q4nv"]["act"],
        "siglip_fc1": "nvfp4",
        "siglip_fc2": "nvfp4",
    },
}
RECIPES["q4w16"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("int4_g128", "gptq"),
        "prefix_mlp_out": ("int4_g128", "gptq"),
        "siglip_fc1": ("int4_g128", "gptq"),
        "siglip_qkv": ("int4_g128", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {},
}
# q4a8_h: hybrid W4A8 — 4.5-bit lin4 on Gemma gate_up_proj (67% of prefix MLP), W8A8 FP8 on Gemma down_proj
# (eliminating post-GeGLU 4-bit error for +220 MB), W8A8 FP8 SigLIP, int4_g128 expert MLPs, BF16 attention
# projections (matching A17 q1v and enabling bit-exact BF16-Attn LoRA compensation).
RECIPES["q4a8_h"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("lin4", "rtn"),
        "prefix_mlp_out": ("fp8_channel", "rtn"),
        "siglip_fc1": ("fp8_channel", "rtn"),
        "siglip_fc2": ("fp8_channel", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
    },
    "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)},
}
# q4nv_h: hybrid Blackwell NVFP4 — GPTQ 4.5-bit NVFP4 on Gemma gate_up_proj (67% of prefix MLP), W8A8 FP8 on
# Gemma down_proj (eliminating post-GeGLU NVFP4 activation outliers), W8A8 FP8 SigLIP, int4_g128 expert MLPs,
# BF16 attention projections (bit-exact BF16-Attn LoRA compensation).
RECIPES["q4nv_h"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("nvfp4", "gptq"),
        "prefix_mlp_out": ("fp8_channel", "rtn"),
        "siglip_fc1": ("fp8_channel", "rtn"),
        "siglip_fc2": ("fp8_channel", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
    },
    "act": {
        "prefix_mlp_in": "nvfp4",
        "prefix_mlp_out": "fp8_token",
        "siglip_fc1": "fp8_token",
        "siglip_fc2": "fp8_token",
        "siglip_qkv": "fp8_token",
    },
}
# q4a8_v: full bandwidth-optimized 4-bit edge recipe for token-merged 2x students (Thor SM110, L4/L40S SM89, RTX SM120):
# 4.5-bit lin4 W4A8 on Gemma MLPs AND SigLIP fc1/fc2, FP8 on SigLIP qkv, int4_g128 on all expert linears, unquantized BF16
# on Gemma attention (~1.15 GB total weights on a 12L/16L student).
RECIPES["q4a8_v"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("lin4", "rtn"),
        "prefix_mlp_out": ("lin4", "rtn"),
        "siglip_fc1": ("lin4", "rtn"),
        "siglip_fc2": ("lin4", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "fp8_token" for c in ACT_CLASSES + ("siglip_qkv",)},
}
# q8i4e: Jetson AGX Orin (SM87) / Ampere W8A8 INT8 Tensor-Core recipe (85 dense TOPS INT8 = 2x Orin's FP16 roof):
# int8_channel + int8_token on Gemma MLPs and SigLIP qkv/fc1/fc2, int4_g128 weight-streaming on the 15-row expert.
RECIPES["q8i4e"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("int8_channel", "rtn"),
        "prefix_mlp_out": ("int8_channel", "rtn"),
        "siglip_fc1": ("int8_channel", "rtn"),
        "siglip_fc2": ("int8_channel", "rtn"),
        "siglip_qkv": ("int8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "int8_token" for c in ACT_CLASSES + ("siglip_qkv",)},
}
# Phase-2 (`fast3x`) full-coverage low-bit recipes: quantize prefix_qkv, prefix_o, siglip_out, and mm_proj too
# (eliminating ~180 MB of residual BF16 GEMMs and fusing activation quant directly into add_rmsnorm / post_ln).
_P2_FULL_ACT = ACT_CLASSES + ("siglip_qkv", "siglip_out", "mm_proj", "prefix_qkv", "prefix_o")
RECIPES["q1v_p2"] = {
    "transforms": {},
    "weights": {
        **{c: ("fp8_channel", "rtn") for c in _P2_FULL_ACT},
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "fp8_token" for c in _P2_FULL_ACT},
}
RECIPES["q4a8_p2"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("lin4", "rtn"),
        "prefix_mlp_out": ("lin4", "rtn"),
        "siglip_fc1": ("lin4", "rtn"),
        "siglip_fc2": ("lin4", "rtn"),
        "siglip_qkv": ("fp8_channel", "rtn"),
        "siglip_out": ("fp8_channel", "rtn"),
        "mm_proj": ("fp8_channel", "rtn"),
        "prefix_qkv": ("fp8_channel", "rtn"),
        "prefix_o": ("fp8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "fp8_token" for c in _P2_FULL_ACT},
}
# q4i8: Universal W4A8-INT8 Tensor-Core recipe (4.25-bit int4_g128 weights unpacked to int8 x int8_token activations).
# Runs natively on SM87 Orin (85 TOPS INT8, cutting DRAM weights 3.5x vs q8i4e) AND SM89/SM110/SM120.
RECIPES["q4i8"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("int4_g128", "gptq"),
        "prefix_mlp_out": ("int4_g128", "gptq"),
        "siglip_fc1": ("int4_g128", "gptq"),
        "siglip_fc2": ("int8_channel", "rtn"),
        "siglip_qkv": ("int8_channel", "rtn"),
        "siglip_out": ("int8_channel", "rtn"),
        "mm_proj": ("int8_channel", "rtn"),
        "prefix_qkv": ("int8_channel", "rtn"),
        "prefix_o": ("int8_channel", "rtn"),
        "expert_mlp_in": ("int4_g128", "rtn"),
        "expert_mlp_out": ("int4_g128", "rtn"),
        "expert_attn": ("int4_g128", "rtn"),
    },
    "act": {c: "int8_token" for c in _P2_FULL_ACT},
}
RECIPES["q4i8_rtn"] = {
    "transforms": {},
    "weights": {k: (fmt, "rtn") for k, (fmt, _) in RECIPES["q4i8"]["weights"].items()},
    "act": dict(RECIPES["q4i8"]["act"]),
}
# Phase-3 (`fast5x` / `droid-r1-2x`) full-GPTQ low-bit recipes:
# - q1v_p3:   all FP8 (GPTQ) + int4_g128 (GPTQ) expert (RTX / L40S / Thor precision leader)
# - q4a8_p3:  blockwise-GPTQ 4.5-bit lin4 MLPs + GPTQ FP8 attn/proj + GPTQ int4_g128 expert (L4 / Thor / L40S bandwidth leader)
# - q4i8_p3:  full-coverage W4A8-INT8 GPTQ (int4_g128 x int8_token across all K%128==0 Gemma/SigLIP linears + GPTQ int8 fc2)
RECIPES["q1v_p3"] = {
    "transforms": {},
    "weights": {
        **{c: ("fp8_channel", "gptq") for c in _P2_FULL_ACT},
        "expert_mlp_in": ("int4_g128", "gptq"),
        "expert_mlp_out": ("int4_g128", "gptq"),
        "expert_attn": ("int4_g128", "gptq"),
    },
    "act": {c: "fp8_token" for c in _P2_FULL_ACT},
}
RECIPES["q4a8_p3"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("lin4", "gptq"),
        "prefix_mlp_out": ("lin4", "gptq"),
        "siglip_fc1": ("lin4", "gptq"),
        "siglip_fc2": ("lin4", "gptq"),
        "siglip_qkv": ("fp8_channel", "gptq"),
        "siglip_out": ("fp8_channel", "gptq"),
        "mm_proj": ("fp8_channel", "gptq"),
        "prefix_qkv": ("fp8_channel", "gptq"),
        "prefix_o": ("fp8_channel", "gptq"),
        "expert_mlp_in": ("int4_g128", "gptq"),
        "expert_mlp_out": ("int4_g128", "gptq"),
        "expert_attn": ("int4_g128", "gptq"),
    },
    "act": {c: "fp8_token" for c in _P2_FULL_ACT},
}
RECIPES["q4a8_p3_rtn"] = {
    "transforms": {},
    "weights": {k: (fmt, "rtn") for k, (fmt, _) in RECIPES["q4a8_p3"]["weights"].items()},
    "act": dict(RECIPES["q4a8_p3"]["act"]),
}
RECIPES["q4i8_p3"] = {
    "transforms": {},
    "weights": {
        "prefix_mlp_in": ("int4_g128", "gptq"),
        "prefix_mlp_out": ("int4_g128", "gptq"),
        "prefix_qkv": ("int4_g128", "gptq"),
        "prefix_o": ("int4_g128", "gptq"),
        "siglip_fc1": ("int4_g128", "gptq"),
        "siglip_fc2": ("int8_channel", "gptq"),
        "siglip_qkv": ("int4_g128", "gptq"),
        "siglip_out": ("int4_g128", "gptq"),
        "mm_proj": ("int4_g128", "gptq"),
        "expert_mlp_in": ("int4_g128", "gptq"),
        "expert_mlp_out": ("int4_g128", "gptq"),
        "expert_attn": ("int4_g128", "gptq"),
    },
    "act": {c: "int8_token" for c in _P2_FULL_ACT},
}
RECIPES["q4i8_p3_rtn"] = {
    "transforms": {},
    "weights": {k: (fmt, "rtn") for k, (fmt, _) in RECIPES["q4i8_p3"]["weights"].items()},
    "act": dict(RECIPES["q4i8_p3"]["act"]),
}
