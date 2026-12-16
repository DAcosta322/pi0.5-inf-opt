#!/usr/bin/env python
"""Checks of the training model (pi05_train/model.py) on the GPU, before anything is trained against it.

  scripts/gpu_run.sh python -m pi05_train.check [--out results/train/check.json]

  golden    per golden sample (openpi JAX bf16: golden/pi05_droid_golden.npz, golden/pi05_libero_golden.npz if
            present): rel L2 of the normalised euler10 chunk, and for sample 0 the prefix embeddings and last-layer K
            (the serving engine reaches about 1e-2 on the chunk; same order expected here).
  batch     all golden samples in one padded batch against one at a time (masking and padding: should agree to
            bf16 rounding), and several noise samples per frame against separate calls.
  grad      a backward pass from the actions to the image tokens (finite, non-zero): what token add-ons train through.
  speed     prefix forward for 32 frames, an euler10 teacher for 32 x 8 samples, and a prefix forward + backward.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.model import Pi05Torch, pack_prefix  # noqa: E402


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def golden(model: Pi05Torch, path: pathlib.Path) -> dict:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    n = meta["num"]
    rows, batch_imgs, batch_ids = [], [], []
    for i in range(n):
        imgs = torch.from_numpy(z[f"images_{i}"])[None]
        ids = [z[f"tokens_{i}"].tolist()]
        batch_imgs.append(imgs)
        batch_ids += ids
        with torch.no_grad():
            h, pos, valid, pos0 = pack_prefix(model, imgs.to(model.device), ids)
            kv = model.prefix(h, pos, valid)
            nz = torch.from_numpy(z["noise"][i]).to(model.device)[None, None]
            a = model.sample(kv, valid, pos0, nz, "euler10")[0, 0].cpu().numpy()
        row = {"i": i, "rel_l2": rel(a, z["actions_norm"][i]), "prompt_len": len(ids[0])}
        if i == 0 and "embeds_0" in z.files:
            row["embeds_rel"] = rel(h[0].float().cpu().numpy(), z["embeds_0"])
            row["k_last_rel"] = rel(kv[-1][0][0].float().cpu().numpy(), z["kv_k_0"][-1])
            row["v_last_rel"] = rel(kv[-1][1][0].float().cpu().numpy(), z["kv_v_0"][-1])
        rows.append(row)
    # batch consistency: all samples in one padded batch
    with torch.no_grad():
        imgs = torch.cat(batch_imgs).to(model.device)
        h, pos, valid, pos0 = pack_prefix(model, imgs, batch_ids)
        kv = model.prefix(h, pos, valid)
        nz = torch.from_numpy(z["noise"][:n]).to(model.device)[:, None]
        a = model.sample(kv, valid, pos0, nz, "euler10")[:, 0].cpu().numpy()
    batch_vs_golden = [rel(a[i], z["actions_norm"][i]) for i in range(n)]
    return {"meta": meta, "rows": rows, "rel_l2_max": max(r["rel_l2"] for r in rows),
            "batch_rel_l2_max": max(batch_vs_golden)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "results/train/check.json"))
    args = p.parse_args()
    report: dict = {}
    model = Pi05Torch(ROOT / "checkpoints/pi05_droid_vllm")
    report["droid"] = golden(model, ROOT / "golden/pi05_droid_golden.npz")
    print("droid golden", json.dumps({k: v for k, v in report["droid"].items() if k != "rows"}), flush=True)
    for r in report["droid"]["rows"]:
        print(" ", r, flush=True)

    # samples per frame vs separate calls (expert batching over S)
    z = np.load(ROOT / "golden/pi05_droid_golden.npz")
    imgs = torch.from_numpy(z["images_0"])[None].to(model.device)
    ids = [z["tokens_0"].tolist()]
    with torch.no_grad():
        h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
        kv = model.prefix(h, pos, valid)
        nz = torch.from_numpy(z["noise"][:4]).to(model.device)[None]  # 4 noises, one frame
        together = model.sample(kv, valid, pos0, nz, "euler10")[0]
        apart = torch.stack([model.sample(kv, valid, pos0, nz[:, j: j + 1], "euler10")[0, 0] for j in range(4)])
    report["samples_vs_separate_rel"] = rel(together.cpu().numpy(), apart.cpu().numpy())
    print("S-batched vs separate", report["samples_vs_separate_rel"], flush=True)

    # gradient through the prefix and expert to the image tokens
    h, pos, valid, pos0 = pack_prefix(model, imgs, ids)
    h = h.detach().requires_grad_(True)
    kv = model.prefix(h, pos, valid, checkpoint=True)
    v = model.velocity(kv, valid, pos0, torch.zeros(1, 1, model.horizon, model.action_dim, device=model.device),
                       torch.ones(1, 1, device=model.device))
    v[..., :8].pow(2).sum().backward()
    g = h.grad.float()
    report["grad"] = {"finite": bool(torch.isfinite(g).all()), "norm_image_rows": float(g[0, :512].norm()),
                      "norm_text_rows": float(g[0, 512:].norm())}
    print("grad", report["grad"], flush=True)

    lib = ROOT / "golden/pi05_libero_golden.npz"
    if lib.exists() and (ROOT / "checkpoints/pi05_libero_vllm/config.json").exists():
        del model
        torch.cuda.empty_cache()
        lm = Pi05Torch(ROOT / "checkpoints/pi05_libero_vllm")
        report["libero"] = golden(lm, lib)
        print("libero golden", json.dumps({k: v for k, v in report["libero"].items() if k != "rows"}), flush=True)
        del lm
        torch.cuda.empty_cache()
        model = Pi05Torch(ROOT / "checkpoints/pi05_droid_vllm")

    # speed, 32 frames of the golden images repeated
    b = 32
    imgs32 = torch.from_numpy(np.stack([z[f"images_{i % 8}"] for i in range(b)])).to(model.device)
    ids32 = [z[f"tokens_{i % 8}"].tolist() for i in range(b)]

    def timed(fn, reps=3):
        fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps * 1e3

    with torch.no_grad():
        h, pos, valid, pos0 = pack_prefix(model, imgs32, ids32)
        kv = model.prefix(h, pos, valid)
        eps = torch.randn(b, 8, model.horizon, model.action_dim, device=model.device)
        report["speed_ms"] = {
            "vision_32x2": timed(lambda: pack_prefix(model, imgs32, ids32)),
            "prefix_32": timed(lambda: model.prefix(h, pos, valid)),
            "euler10_32x8": timed(lambda: model.sample(kv, valid, pos0, eps, "euler10")),
        }

    def fwd_bwd():
        hh = h.detach().requires_grad_(True)
        kv2 = model.prefix(hh, pos, valid, checkpoint=True)
        vv = model.velocity(kv2, valid, pos0, eps[:, :2], torch.ones(b, 2, device=model.device))
        vv.float().pow(2).mean().backward()

    report["speed_ms"]["prefix_fwd_bwd_32_ckpt"] = timed(fwd_bwd, reps=2)
    report["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    print("speed", report["speed_ms"], "max mem", report["max_mem_gb"], flush=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
