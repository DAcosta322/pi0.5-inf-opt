#!/usr/bin/env python
"""Fold a one-pass model's systematic action offset into a copy of its checkpoint (2026-12-16).

The one-pass adapter a8_k1 shifts the mean of some joints with the same sign on every frame set R1 has scored (dev, test
and a second test set): joint 7 by +0.02 to +0.05 seed-std units, joint 5 by about -0.015. A constant per-dimension
offset fitted on the dev frames removes that part. Under schedule=euler1 a sample is x = noise - v (the steps of every
schedule sum to -1; pi05_vllm/sampler.py), and v = action_out_proj(h) ends in a bias, so adding m to
expert.action_out_proj.bias moves every one-pass sample by exactly -m in normalised action space. Under several passes
the same change is not exact, so the script is for one-pass models.

m is the mean of (candidate - null) over R1 arrays on the dev frames (scripts/r1_sample.py: the same frames and noise
seeds B in both arms), over samples and the first H executed actions, averaged over the clean and perturbed subsets
with equal weight (R1 checks each). It is converted to normalised units with the checkpoint's action quantiles
(unnormalise: robot = (x + 1) / 2 * (q99 - q01) + q01). Only the joints are corrected by default: the gripper's
offset is small and changes sign between frame sets.

Every file of --model is copied to --out; the shard holding the bias is rewritten. The weights are otherwise the
model's own, so its quantisation artifact still applies (pi05_vllm/quant_apply.py checks action_out_proj.weight).
The fit is written to <out>/bias_correction.json.
  python scripts/bias_correct.py --model checkpoints/a8_k1 --out checkpoints/a8_k1b \
      --cand results/r1_dev_a8_k1/cand__<config>__<digest>.npz --null results/r1_dev/null__lossless__<digest>.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BIAS = "expert.action_out_proj.bias"
DIM_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6", "j7", "grip")


def offsets(cand_path: str, null_path: str, horizon: int) -> dict:
    """Mean robot-space offset (candidate - null) per dimension: per subset and their equal-weight average."""
    with np.load(cand_path, allow_pickle=False) as c, np.load(null_path, allow_pickle=False) as n:
        for k in ("episode", "kind", "frame"):
            if k in c.files and k in n.files and not np.array_equal(c[k], n[k]):
                raise SystemExit(f"{cand_path} and {null_path} do not hold the same frames ({k})")
        cr, nr = np.asarray(c["robot"], np.float64), np.asarray(n["robot"], np.float64)
        kind = c["kind"] if "kind" in c.files else np.asarray(["clean"] * cr.shape[0])
    if cr.shape != nr.shape:
        raise SystemExit(f"shape mismatch: {cr.shape} {nr.shape}")
    d = (cr[:, :, :horizon] - nr[:, :, :horizon]).mean(axis=(1, 2))  # [F, 8] per frame
    ref = nr[:, :, :horizon]
    sigma = np.sqrt(ref.var(axis=1, ddof=1).mean(axis=(0, 1)))  # R1's seed std (scripts/dist_gate.seed_std)
    subsets = {"clean": kind == "clean", "perturbed": kind != "clean"}
    per = {s: d[m].mean(axis=0) for s, m in subsets.items() if m.any()}
    mean = np.mean(list(per.values()), axis=0)
    return {"robot": mean, "per_subset_robot": per, "seed_std": sigma}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cand", required=True, help="R1 candidate arm of --model on the dev frames (scripts/r1_sample.py)")
    p.add_argument("--null", required=True, help="R1 null arm on the same frames")
    p.add_argument("--dims", default="0,1,2,3,4,5,6", help="robot dimensions to correct (default: the joints)")
    p.add_argument("--horizon", type=int, default=8, help="executed actions R1 scores")
    args = p.parse_args()

    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    from pi05_vllm.openpi_compat import load_norm_stats

    src, dst = pathlib.Path(args.model), pathlib.Path(args.out)
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    fit = offsets(args.cand, args.null, args.horizon)
    dims = [int(x) for x in args.dims.split(",") if x]
    stats = load_norm_stats(src / json.loads((src / "config.json").read_text()).get("norm_stats_file", "norm_stats.json"))
    q01, q99 = stats["actions"].q01, stats["actions"].q99
    half = (q99[:8] - q01[:8] + 1e-6) / 2.0
    m_norm = np.zeros(8)
    m_norm[dims] = fit["robot"][dims] / half[dims]

    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index[BIAS]
    dst.mkdir(parents=True)
    for f in sorted(src.iterdir()):
        if f.is_file() and f.name != shard:
            shutil.copy2(f, dst / f.name)
    with safe_open(str(src / shard), "pt") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    b = tensors[BIAS]
    old = b.float().clone()
    new = old.clone()
    new[:8] += torch.tensor(m_norm, dtype=torch.float32)  # x = noise - v: +m on the bias moves samples by -m
    tensors[BIAS] = new.to(b.dtype)
    save_file(tensors, str(dst / shard), metadata=meta)
    report = {
        "model": str(src), "out": str(dst), "cand": args.cand, "null": args.null, "dims": dims,
        "horizon": args.horizon,
        "offset_robot": dict(zip(DIM_NAMES, np.round(fit["robot"], 6).tolist())),
        "offset_seed_std": dict(zip(DIM_NAMES, np.round(fit["robot"] / fit["seed_std"], 4).tolist())),
        "per_subset_seed_std": {s: dict(zip(DIM_NAMES, np.round(v / fit["seed_std"], 4).tolist()))
                                for s, v in fit["per_subset_robot"].items()},
        "bias_change_normalised": dict(zip(DIM_NAMES, np.round(m_norm, 6).tolist())),
        "bias_old": np.round(old[:8].numpy(), 6).tolist(),
        "bias_new_stored": np.round(tensors[BIAS][:8].float().numpy(), 6).tolist(),
    }
    (dst / "bias_correction.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
