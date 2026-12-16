#!/usr/bin/env python
"""The fast lane's merge and prop levers against the reference model (pi05_train/model.py), on the DROID golden inputs.

merge=vit:K (pi05_vllm/lossy.py) averages SigLIP's residual stream over 2x2 patches before SigLIP layer K, so pool2's 128
image tokens leave SigLIP directly. prop=M (prefix, expert, both) adds log 4 (rounded to bf16) to the pooled tokens' attention logits in Gemma
and/or the expert; the reference gets the same bias through its attention masks. For each variant given, and for
tokens=pool2 alone as the baseline, on every golden sample
(same images, prompt and noise; euler10, bf16 weights, kernels=fake):
  fast vs torch   relative L2 between the fast lane's and the reference model's normalised chunks (pool2 alone: the
                  two implementations differ by bf16 rounding only; with the lever they must differ by about as much)
  lever effect    relative L2 of each implementation's merged chunk against its own pool2 chunk (should agree)
A lever fails when its worst fast-vs-torch distance exceeds max(2 x pool2's, 0.02): "[status] FAILED".
--base SPEC (e.g. weights=q1v,kernels=best) also runs SPEC,tokens=pool2 and SPEC,tokens=pool2,merge=vit:K and reports
their lever effect (informational: low-bit lanes cannot match the bf16 reference exactly). The reference model runs
first and is freed before the engine starts. --model may be a distilled checkpoint (pi05_train/train_distill.py).

  scripts/gpu_run.sh python bench/merge_check.py --merge 6 --merge 3 --prop both [--base SPEC] [--out FILE]
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rel_l2(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--golden", default=str(ROOT / "golden/pi05_droid_golden.npz"))
    p.add_argument("--merge", type=int, action="append", default=[], help="K of merge=vit:K (repeatable)")
    p.add_argument("--prop", action="append", default=[], choices=("prefix", "expert", "both"),
                   help="M of prop=M (repeatable)")
    p.add_argument("--base", default="", help="a LossyConfig spec whose lanes also run, with and without the lever")
    p.add_argument("--out", default=str(ROOT / "results/merge_check.json"))
    args = p.parse_args()
    if not args.merge and not args.prop:
        p.error("give at least one --merge K or --prop M")

    import torch

    g = np.load(args.golden)
    meta = json.loads(str(g["meta"]))
    n = meta["num"]
    # variants: None is tokens=pool2 alone; ("vit", K) is merge=vit:K; ("prop", M) is prop=M
    levels = [None, *[("vit", k) for k in args.merge], *[("prop", m) for m in args.prop]]
    suffix = {None: "", **{lv: (f",merge=vit:{lv[1]}" if lv[0] == "vit" else f",prop={lv[1]}")
                            for lv in levels[1:]}}

    from pi05_train.model import Pi05Torch, assemble
    from pi05_train.train_distill import pool2_rows
    from pi05_vllm.lossy import PROP_BIAS

    model = Pi05Torch(args.model, device="cuda", dtype=torch.bfloat16)
    torch_out: dict = {lv: [] for lv in levels}
    with torch.no_grad():
        for i in range(n):
            imgs = torch.from_numpy(g[f"images_{i}"])[None].cuda()
            cams = imgs.shape[1]
            ids = [g[f"tokens_{i}"].tolist()]
            nz = torch.from_numpy(g["noise"][i]).cuda()[None, None]
            tok = model.vision(imgs.flatten(0, 1)).view(1, cams * 256, -1)
            pooled, ipos = pool2_rows(tok, cams)
            for lv in levels:
                merged = lv is not None and lv[0] == "vit"
                rows = model.vision(imgs.flatten(0, 1), pool_at=lv[1]).view(1, cams * 64, -1) if merged else pooled
                mode = lv[1] if lv is not None and lv[0] == "prop" else "none"
                img_bias = torch.full((rows.shape[1],), PROP_BIAS, device=rows.device) if mode != "none" else None
                h, pos, valid, bias, pos0 = assemble(model, rows, ipos, img_bias, ids, cams)
                kv = model.prefix(h, pos, valid, bias=bias if mode in ("prefix", "both") else None)
                out = model.sample(kv, valid, pos0, nz, "euler10", bias=bias if mode in ("expert", "both") else None)
                torch_out[lv].append(out[0, 0].float().cpu().numpy())
    del model
    gc.collect()
    torch.cuda.empty_cache()

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath

    llm = make_llm(args.model)
    specs = {("", lv): "tokens=pool2" + suffix[lv] for lv in levels}
    if args.base:
        specs.update({(args.base, lv): f"{args.base},tokens=pool2" + suffix[lv] for lv in levels})
    lanes = {k: Pi05FastPath.from_llm(llm, lossy=spec) for k, spec in specs.items()}
    fast_out: dict = {k: [] for k in specs}
    for k in specs:  # lane-major: low-bit lanes swap the model's weights, once per group here
        for i in range(n):
            nz = g["noise"][i].astype(np.float32)
            fast_out[k].append(lanes[k].infer(g[f"images_{i}"], g[f"tokens_{i}"].tolist(), noise=nz))

    report: dict = {"golden": meta, "model": args.model, "levels": {}}
    base = max(rel_l2(fast_out["", None][i], torch_out[None][i]) for i in range(n))
    report["pool2_fast_vs_torch_max"] = base
    print(f"tokens=pool2: fast vs torch rel L2 max {base:.4f}", flush=True)
    failed = []
    for lv in levels[1:]:
        name = suffix[lv][1:]
        fv = [rel_l2(fast_out["", lv][i], torch_out[lv][i]) for i in range(n)]
        eff_fast = [rel_l2(fast_out["", lv][i], fast_out["", None][i]) for i in range(n)]
        eff_torch = [rel_l2(torch_out[lv][i], torch_out[None][i]) for i in range(n)]
        bound = max(2 * base, 0.02)
        ok = max(fv) <= bound
        report["levels"][name] = {"fast_vs_torch": fv, "fast_vs_torch_max": max(fv), "bound": bound,
                                  "effect_fast": eff_fast, "effect_torch": eff_torch, "pass": ok}
        print(f"{name}: fast vs torch max {max(fv):.4f} (bound {bound:.4f}) -> {'ok' if ok else 'FAILED'}; "
              f"effect mean fast {np.mean(eff_fast):.4f} torch {np.mean(eff_torch):.4f}", flush=True)
        if not ok:
            failed.append(name)
        if args.base:
            eb = [rel_l2(fast_out[args.base, lv][i], fast_out[args.base, None][i]) for i in range(n)]
            report["levels"][name].update(base=args.base, effect_base_fast=eb)
            print(f"  on {args.base}: effect mean {np.mean(eb):.4f} (reference, bf16: {np.mean(eff_torch):.4f})",
                  flush=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"[status] {'FAILED' if failed else 'ok'}", flush=True)


if __name__ == "__main__":
    main()
