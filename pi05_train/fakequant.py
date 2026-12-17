"""Deployed numerics in the training model (2026-12-17, strict 5 ms plan, stage 2).

install(model, "q1v") gives a Pi05Torch the weights a quantisation artifact deploys (dequantised codes and its bias
corrections, from pi05_vllm.quant_apply.artifact_tensors, fused qkv / gate_up split back into the checkpoint's
parts) and runs the artifact's activation quantisation on those linears' inputs (quant_formats.act_fake_quant, the
same function the engine's kernels=fake lane hooks in), with straight-through gradients. Add-ons trained on top of it
(sampler heads, adapters) see the prefix K/V the fast lane computes, up to the real kernels' summation order.

reference(model) switches back to the original bf16 weights and plain linears inside a `with` block: R1's reference is
the original model, so training evals compute their teacher there.

The model's own code is unchanged: install() keeps both weight dicts (unchanged tensors shared) and sets an
instance-level `lin`, which every linear of Pi05Torch goes through.
"""

from __future__ import annotations

import contextlib
import pathlib
import types

import torch

from pi05_vllm import quant_apply as qa
from pi05_vllm.quant_formats import act_fake_quant


def _config(cfg: dict) -> types.SimpleNamespace:
    """The attribute view of a config dict that quant_apply's helpers read."""
    return types.SimpleNamespace(**{k: _config(v) if isinstance(v, dict) else v for k, v in cfg.items()})


def _parts(pname: str) -> list[str]:
    """A model parameter name -> the checkpoint's names (qkv_proj -> q/k/v_proj, gate_up_proj -> gate/up_proj)."""
    for fused, parts in qa._FUSED.items():
        if f".{fused}." in pname:
            return [pname.replace(f".{fused}.", f".{p}.") for p in parts]
    return [pname]


def deployed(model, name: str) -> tuple[dict[str, torch.Tensor], dict[str, str], set[str]]:
    """(the tensors the artifact changes, under the checkpoint's names; {linear name: activation format};
    linears that get a bias the checkpoint does not have)."""
    meta = qa.read_meta(name)
    if meta["recipe"].get("transforms"):
        raise ValueError(f"{name}: artifacts with fold / rotation transforms are not supported here")
    ck = qa.project_path(meta["checkpoint"]).resolve()
    if ck != pathlib.Path(model.dir).resolve():
        raise ValueError(f"{name} was calibrated on {ck}, the model is {model.dir}")
    _, tensors = qa.artifact_tensors(name, _config(model.cfg))
    new: dict[str, torch.Tensor] = {}
    for pname, t in tensors.items():
        names = _parts(pname)
        if len(names) == 1:
            new[pname] = t
            continue
        rows = [model.w[n.rsplit(".", 1)[0] + ".weight"].shape[0] for n in names]
        if sum(rows) != t.shape[0]:
            raise ValueError(f"{pname}: {t.shape[0]} rows, the checkpoint's parts have {rows}")
        new.update(zip(names, torch.split(t, rows)))
    for n, t in new.items():
        if n.endswith(".weight") and (n not in model.w or model.w[n].shape != t.shape):
            raise ValueError(f"{name}: {n} {tuple(t.shape)} does not match the model")
    acts: dict[str, str] = {}
    for cls, fmt in meta["recipe"].get("act", {}).items():
        for tmpl in qa.CLASSES[cls]:
            for i in range(64):
                for n in _parts(tmpl.format(i=i) + ".weight"):
                    if n in model.w:
                        acts[n[: -len(".weight")]] = fmt
    extra_bias = {n[: -len(".bias")] for n in new if n.endswith(".bias") and n not in model.w}
    return new, acts, extra_bias


def _lin(self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
    from pi05_train.model import Pi05Torch

    st = self._fq
    fmt = st["acts"].get(name)
    if fmt is not None:
        last = st["last"]
        if last is not None and last[0] is x and last[1] == fmt:  # gate / up and q / k / v share one input
            x = last[2]
        else:
            q = act_fake_quant(x.detach(), fmt)
            xq = x + (q - x).detach() if x.requires_grad else q  # straight through
            st["last"] = (x, fmt, xq)
            x = xq
    y = Pi05Torch.lin(self, x, name, bias)
    if not bias and name in st["extra_bias"]:
        y = y + self.w[name + ".bias"].to(y.dtype)
    return y


def _enable(model) -> None:
    model.w = model._fq["dep"]
    model.lin = types.MethodType(_lin, model)
    model._cond_cache = {}


def _disable(model) -> None:
    model.w = model._fq["ref"]
    model.__dict__.pop("lin", None)
    model._fq["last"] = None
    model._cond_cache = {}


def install(model, name: str) -> dict:
    """Give `model` the deployed numerics of artifact `name` (results/quant/<name>.json). Returns a summary."""
    if getattr(model, "_fq", None) is not None:
        raise RuntimeError(f"numerics {model._fq['name']!r} already installed")
    new, acts, extra_bias = deployed(model, name)
    ref = model.w
    dep = dict(ref)
    dep.update({k: v.to(device=model.device, dtype=model.dtype) for k, v in new.items()})
    model._fq = {"name": name, "ref": ref, "dep": dep, "acts": acts, "extra_bias": extra_bias, "last": None}
    _enable(model)
    return {"artifact": name, "weights": len(new), "act_quantised": len(acts),
            "act_formats": sorted(set(acts.values())), "extra_bias": len(extra_bias)}


@contextlib.contextmanager
def reference(model):
    """The original weights and plain linears inside the block (a no-op without install)."""
    if getattr(model, "_fq", None) is None:
        yield model
        return
    _disable(model)
    try:
        yield model
    finally:
        _enable(model)
