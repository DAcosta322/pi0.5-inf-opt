#!/usr/bin/env python
"""How long the derivative of the actions takes between calls (2026-12-17; the idea: bench/linear_probe.py, bench/linear_full_probe.py).

J [R, 2, 256, 1152] = d(R combinations of the first 8 x 8 actions) / d(hidden state before SigLIP layer k) on one frame, in plain PyTorch
bf16: one forward pass with its graph, then R backward passes as one batch (grad with is_grads_batched, SDPA's math backend; or the
frame repeated R times with any backend). Also: J applied to the next frame's state change against central differences in fp32, and the
product's own time. A call would run SigLIP's first k layers and that product.
  python bench/jacobian_time.py --out results/jacobian_time.json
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
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--small", default="checkpoints/f3")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "results/jacobian_time.json"))
    args = p.parse_args()
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from pi05_train.model import Pi05Torch, assemble
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_train.train_distill import pool2_rows

    dev, res = "cuda", {}
    items = eval_pairs(ROOT / "data/droid101_dev.npz", str(ROOT / "checkpoints/pi05_droid_vllm"), 4, predict=True)

    def build(path, pooled, dtype):
        m = Pi05Torch(str(ROOT / path), device=dev, dtype=dtype)
        W, skip = m.w, int((m.cfg.get("distilled") or {}).get("skip", 0))

        def layers(x, a, b):
            for i in range(a, b):
                x = m._vision_layer(i, x)
            return x

        def state(img, k):
            q = "vision_tower.vision_model.embeddings."
            x = F.conv2d(img.permute(0, 3, 1, 2).to(dtype) / 255.0 * 2.0 - 1.0, W[q + "patch_embedding.weight"], W[q + "patch_embedding.bias"], stride=14)
            return layers(x.flatten(2).transpose(1, 2) + W[q + "position_embedding.weight"], 0, k)

        def act(x, k, ids, noise):  # x [b * 2, 256, 1152], noise [b, 1, H, A] -> [b, 64]
            q, b = "vision_tower.vision_model.post_layernorm.", x.shape[0] // 2
            x = layers(x, k, m.VL)
            tok = m.lin(F.layer_norm(x, (x.shape[-1],), W[q + "weight"], W[q + "bias"], 1e-6), "multi_modal_projector", True).view(b, 512, -1)
            img, at = pool2_rows(tok, 2) if pooled else (tok, torch.arange(512, device=dev).float())
            h, pos, valid, _, pos0 = assemble(m, img, at, None, ids * b)
            kv = m.prefix(h, pos, valid, skip=skip)
            if pooled:  # the small model's one pass at t = 0.7
                y = -0.7 * m.velocity(kv, valid, pos0, noise, torch.full(noise.shape[:2], 0.7, device=dev))
            else:
                y = m.sample(kv, valid, pos0, noise, "euler10")
            return y[:, 0, :8, :8].float().reshape(b, 64)

        return state, act

    for name, path, pooled in (("original model, 10 steps, 512 tokens", "checkpoints/pi05_droid_vllm", False),
                               ("small model, 1 pass, 128 tokens", args.small, True)):
        state, act = build(path, pooled, torch.bfloat16)
        b = to_device(collate(items[:1]), dev)
        noise = torch.randn(1, 1, 15, 32, device=dev, generator=torch.Generator(dev).manual_seed(0))
        basis = torch.linalg.qr(torch.randn(64, 64, device=dev, generator=torch.Generator(dev).manual_seed(1)))[0]
        keep = {}
        for k in (9, 14):
            with torch.no_grad():
                x0, x1 = state(b["old"][0], k), state(b["new"][0], k)
            for r in (8, 16):
                def batched():
                    x = x0.detach().clone().requires_grad_(True)
                    with sdpa_kernel(SDPBackend.MATH):
                        y = act(x, k, b["ids"], noise)[0] @ basis[:, :r]
                        return torch.autograd.grad(y, x, torch.eye(r, device=dev), is_grads_batched=True)[0]

                def repeated():
                    x = x0.detach().repeat(r, 1, 1).requires_grad_(True)
                    y = (act(x, k, b["ids"], noise.expand(r, -1, -1, -1)) * basis[:, :r].T).sum()
                    return torch.autograd.grad(y, x)[0].view(r, 2, 256, 1152)

                for how, fn in (("one graph, batched backward", batched), ("repeated frame", repeated)):
                    key = f"{name}; layer {k}, {r} directions; {how}"
                    try:
                        torch.cuda.reset_peak_memory_stats()
                        ts = []
                        for _ in range(args.iters):
                            torch.cuda.synchronize()
                            a = time.perf_counter()
                            J = fn()
                            torch.cuda.synchronize()
                            ts.append((time.perf_counter() - a) * 1e3)
                        res[key] = {"ms": round(float(np.median(ts[2:])), 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                        keep[k, r] = (J.float() * (x1 - x0).float()).flatten(1).sum(1).cpu()
                    except Exception as e:  # noqa: BLE001
                        res[key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                    print(key, res[key], flush=True)
        # the call's own part: J (x1 - x0), J kept in bf16
        Jb, d0 = J.to(torch.bfloat16).flatten(1).contiguous(), x0.flatten()
        torch.cuda.synchronize()
        a = time.perf_counter()
        for _ in range(500):
            F.linear((x1.flatten() - d0)[None], Jb)
        torch.cuda.synchronize()
        res[f"{name}; the product on a call, ms"] = round((time.perf_counter() - a) * 2, 4)
        state = act = None
        del J, Jb
        torch.cuda.empty_cache()
        state, act = build(path, pooled, torch.float32)
        with torch.no_grad():
            for (k, r), got in keep.items():
                x0, x1 = state(b["old"][0], k), state(b["new"][0], k)
                fd = (act(x0 + 0.1 * (x1 - x0), k, b["ids"], noise) - act(x0 - 0.1 * (x1 - x0), k, b["ids"], noise))[0] / 0.2
                want = (fd @ basis[:, :r]).cpu()
                res[f"{name}; layer {k}, {r} directions; J against fp32 differences, relative"] = round(float((got - want).norm() / want.norm()), 4)
        state = act = None
        torch.cuda.empty_cache()
        print({k: v for k, v in res.items() if "relative" in k or "product" in k}, flush=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
