#!/usr/bin/env python
"""The fast lane's freeze lever against the reference model (pi05_train/model.py), on the DROID golden inputs.

For each freeze=img:L given, and for the lossless lane as the baseline, on every golden sample (same images, prompt
and noise; euler10, bf16 weights, kernels=fake):
  fast vs torch       relative L2 between the fast lane's and the reference model's normalised chunks. Lossless, the
                      two implementations differ by bf16 rounding only; with the lever they must differ by about as
                      much (else the fast lane does not implement the lever the reference model defines).
  lever effect        relative L2 of each implementation's freeze chunk against its own lossless chunk (should agree).
A lever fails when its worst fast-vs-torch distance exceeds max(2 x the lossless one, 0.02): "[status] FAILED".
--base SPEC (e.g. weights=q1v,kernels=best,depth=skip:1) adds lanes SPEC and SPEC,freeze=img:L, and reports their
lever effect next to the reference model's with the same depth (informational: the reference has no low-bit
weights, so the low-bit lanes cannot match it exactly; a lever effect far from the reference's flags a bug on the
low-bit path). The reference model runs first and is freed before the engine starts.

  scripts/gpu_run.sh python bench/freeze_check.py --freeze 15 --freeze 14 [--base SPEC] [--out results/freeze_check.json]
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
    p.add_argument("--freeze", type=int, action="append", required=True, help="L of freeze=img:L (repeatable)")
    p.add_argument("--base", default="", help="a LossyConfig spec whose lanes also run, with and without the lever")
    p.add_argument("--out", default=str(ROOT / "results/freeze_check.json"))
    args = p.parse_args()

    import torch

    g = np.load(args.golden)
    meta = json.loads(str(g["meta"]))
    n = meta["num"]
    levels = [None, *args.freeze]

    from pi05_train.model import Pi05Torch, pack_prefix
    from pi05_vllm.lossy import LossyConfig

    skips = sorted({0, LossyConfig.parse(args.base).skip_layers if args.base else 0})

    model = Pi05Torch(args.model, device="cuda", dtype=torch.bfloat16)
    torch_out: dict = {(sk, lv): [] for sk in skips for lv in levels}
    with torch.no_grad():
        for i in range(n):
            imgs = torch.from_numpy(g[f"images_{i}"])[None].cuda()
            ids = [g[f"tokens_{i}"].tolist()]
            h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
            rows = imgs.shape[1] * 256
            nz = torch.from_numpy(g["noise"][i]).cuda()[None, None]
            for sk in skips:
                for lv in levels:
                    kv = model.prefix(h, pos, valid, skip=sk, freeze=None if lv is None else (rows, lv))
                    torch_out[sk, lv].append(model.sample(kv, valid, pos0, nz, "euler10")[0, 0].float().cpu().numpy())
    del model
    gc.collect()
    torch.cuda.empty_cache()

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath

    llm = make_llm(args.model)
    specs = {("", lv): None if lv is None else f"freeze=img:{lv}" for lv in levels}
    if args.base:
        specs.update({(args.base, lv): args.base if lv is None else f"{args.base},freeze=img:{lv}" for lv in levels})
    lanes = {k: Pi05FastPath.from_llm(llm, lossy=spec) for k, spec in specs.items()}
    fast_out: dict = {k: [] for k in specs}
    for k in specs:  # lane-major: low-bit lanes swap the model's weights, once per group here
        for i in range(n):
            nz = g["noise"][i].astype(np.float32)
            fast_out[k].append(lanes[k].infer(g[f"images_{i}"], g[f"tokens_{i}"].tolist(), noise=nz))

    report: dict = {"golden": meta, "levels": {}}
    base = max(rel_l2(fast_out["", None][i], torch_out[0, None][i]) for i in range(n))
    report["lossless_fast_vs_torch_max"] = base
    print(f"lossless: fast vs torch rel L2 max {base:.4f}", flush=True)
    failed = []
    for lv in args.freeze:
        fv = [rel_l2(fast_out["", lv][i], torch_out[0, lv][i]) for i in range(n)]
        eff_fast = [rel_l2(fast_out["", lv][i], fast_out["", None][i]) for i in range(n)]
        eff_torch = [rel_l2(torch_out[0, lv][i], torch_out[0, None][i]) for i in range(n)]
        bound = max(2 * base, 0.02)
        ok = max(fv) <= bound
        report["levels"][f"img:{lv}"] = {"fast_vs_torch": fv, "fast_vs_torch_max": max(fv), "bound": bound,
                                         "effect_fast": eff_fast, "effect_torch": eff_torch, "pass": ok}
        print(f"freeze=img:{lv}: fast vs torch max {max(fv):.4f} (bound {bound:.4f}) -> {'ok' if ok else 'FAILED'}; "
              f"effect mean fast {np.mean(eff_fast):.4f} torch {np.mean(eff_torch):.4f}", flush=True)
        if not ok:
            failed.append(lv)
        if args.base:
            sk = skips[-1]
            eb = [rel_l2(fast_out[args.base, lv][i], fast_out[args.base, None][i]) for i in range(n)]
            et = [rel_l2(torch_out[sk, lv][i], torch_out[sk, None][i]) for i in range(n)]
            report["levels"][f"img:{lv}"].update(base=args.base, effect_base_fast=eb, effect_base_torch=et)
            print(f"  on {args.base}: effect mean fast {np.mean(eb):.4f}, reference (skip {sk}) {np.mean(et):.4f}",
                  flush=True)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"[status] {'FAILED' if failed else 'ok'}", flush=True)


if __name__ == "__main__":
    main()
