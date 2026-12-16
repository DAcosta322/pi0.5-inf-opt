#!/usr/bin/env python
"""Derive a quantisation artifact from an existing one, on the CPU.

The base artifact's tensors are copied unchanged (codes, scales, bias corrections), and every linear of each added class
gets round-to-nearest codes from the checkpoint's fp32 weights. Only bias-free classes can be added: for them
quant_formats.rtn uses no calibration statistics, so the codes are exactly what scripts/calibrate_quant.py would write.
The recipe is the base recipe plus the added classes, and the artifact records which artifact it came from.
--keep-bias also admits classes with a bias: their codes are round-to-nearest without the bias correction that
calibrate_quant would add (the checkpoint's bias stays); the recipe records the method as "rtn" all the same, so name
such artifacts apart (q1v). --act class:format adds activation quantisation for added classes. --drop removes
classes of the base first (their tensors, weight formats and activation formats), so --add can re-add them in
another format.

  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/derive_artifact.py --base q1a --add expert_attn:fp8_channel --name q1b
  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/derive_artifact.py --base q1a --add siglip_qkv:fp8_channel \
      --act siglip_qkv:fp8_token --keep-bias --name q1v
  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/derive_artifact.py --base q1v --drop expert_mlp_in,expert_mlp_out \
      --add expert_mlp_in:int4_g128,expert_mlp_out:int4_g128,expert_attn:int4_g128 --name q1v4e
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--add", required=True, help="comma list of class:format (round to nearest)")
    p.add_argument("--name", required=True)
    p.add_argument("--keep-bias", action="store_true", help="allow biased classes (no bias correction)")
    p.add_argument("--act", default="", help="comma list of class:format activation quantisation for added classes")
    p.add_argument("--drop", default="", help="comma list of base classes to remove before adding")
    args = p.parse_args()

    import torch
    from safetensors import safe_open

    from pi05_vllm import quant_apply as qa
    from pi05_vllm.quant_formats import decode, encode

    meta = qa.read_meta(args.base)
    if args.name in qa.RECIPES and qa.artifact_paths(args.name)[0].exists():
        print(f"note: overwriting results/quant/{args.name}")
    reader = qa.CheckpointReader(meta["checkpoint"])
    _, st_path = qa.artifact_paths(args.base)
    tensors: dict[str, dict] = {}
    with safe_open(str(st_path), "pt") as f:
        for pname, info in meta["tensors"].items():
            entry = dict(info)
            entry["codes"] = f.get_tensor(pname + ".codes")
            entry["scales"] = f.get_tensor(pname + ".scales")
            if "bias_name" in info:
                entry["bias"] = f.get_tensor(pname + ".bias")
            tensors[pname] = entry
    recipe = copy.deepcopy(meta["recipe"])
    for cls in (c for c in args.drop.split(",") if c):
        if cls not in recipe["weights"]:
            raise SystemExit(f"--drop {cls}: {args.base} does not quantise it")
        gone = [pname for pname, e in tensors.items() if e["class"] == cls]
        for pname in gone:
            del tensors[pname]
        del recipe["weights"][cls]
        recipe.get("act", {}).pop(cls, None)
        print(f"{cls}: dropped {len(gone)} tensors", flush=True)
    for item in args.add.split(","):
        cls, fmt = item.split(":")
        if cls in recipe["weights"]:
            raise SystemExit(f"{args.base} already quantises {cls}")
        templates = qa.CLASSES[cls]
        n = 0
        for tmpl in templates:
            for i in range(1000):
                path = tmpl.format(i=i)
                pname = path + ".weight"
                probe = re.sub(r"\.(qkv_proj|gate_up_proj)\.", lambda m: {"qkv_proj": ".q_proj.",
                                                                           "gate_up_proj": ".gate_proj."}[m.group(1)],
                               pname)
                if probe not in reader:
                    break
                if (path + ".bias" in reader or path.replace("qkv_proj", "q_proj") + ".bias" in reader) and \
                        not args.keep_bias:
                    raise SystemExit(f"{path} has a bias: its RTN codes need calibration statistics (calibrate_quant)"
                                     f" unless --keep-bias")
                w = qa.fused_checkpoint_tensor(reader, pname, torch.float32)
                codes, scales = encode(w, fmt)
                q = decode(codes, scales, fmt, torch.float32)
                tensors[pname] = {"codes": codes, "scales": scales, "format": fmt, "method": "rtn", "class": cls,
                                  "rel_fro_err": float((w - q).norm() / w.norm())}
                n += 1
        if n == 0:
            raise SystemExit(f"no checkpoint tensors for class {cls}")
        recipe["weights"][cls] = [fmt, "rtn"]
        print(f"{cls}: {n} tensors as {fmt}", flush=True)
    added = {item.split(":")[0] for item in args.add.split(",")}
    for item in (s for s in args.act.split(",") if s):
        cls, fmt = item.split(":")
        if cls not in added:
            raise SystemExit(f"--act {item}: {cls} is not an added class")
        recipe.setdefault("act", {})[cls] = fmt
    if args.name in qa.RECIPES:
        want = {c: list(v) for c, v in qa.RECIPES[args.name]["weights"].items()}
        got = {c: list(v) for c, v in recipe["weights"].items()}
        if want != got or qa.RECIPES[args.name]["act"] != recipe["act"]:
            raise SystemExit(f"derived recipe differs from RECIPES[{args.name!r}]: {got} vs {want}")
    extra = {k: meta[k] for k in ("calibration", "transform_rel_l2_max") if k in meta}
    extra["derived_from"] = {"name": args.base, "digest": meta["digest"], "added": args.add, "act": args.act,
                             "keep_bias": args.keep_bias, **({"dropped": args.drop} if args.drop else {})}
    out = qa.save_artifact(args.name, recipe, meta["checkpoint"], tensors, extra)
    print(f"wrote results/quant/{args.name} ({len(tensors)} tensors), digest {out['digest']}")


if __name__ == "__main__":
    main()
