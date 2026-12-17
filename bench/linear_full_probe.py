#!/usr/bin/env python
"""The original model's own derivative between calls (2026-12-17): bench/linear_probe.py's question without a small model.

Between calls the original model runs on the earlier frame (predicted state in the prompt) and is differentiated there, for the noise
drawn in advance and through all 10 steps:
  X(newest) ~ X(earlier) + J (state_new - state_old) + sum over the 8 state entries d of [X(earlier, entry d as it is now) - X(earlier)]
state_*: the hidden state before SigLIP layer k. A call would run SigLIP's first k layers on the newest frame and two small sums. J's
product is measured by central differences in fp32, no J is built. The state terms would be tabulated between calls for a few bins around
the prediction. Arms: each part alone and together; "old": the earlier frame's actions read one step late.
  python bench/linear_full_probe.py --out results/linear_full_probe.npz
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--per-kind", type=int, default=4)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--vit", default="4,9,14,20,27")
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--out", default=str(ROOT / "results/linear_full_probe.npz"))
    args = p.parse_args()
    from bench.linear_probe import analyse

    if args.analyse:
        return analyse(args.out)
    import torch.nn.functional as F

    from pi05_train.model import Pi05Torch, assemble
    from pi05_train.data import PromptIds
    from pi05_train.train_bridge import collate, eval_pairs, to_device
    from pi05_vllm.openpi_compat import discretize_state

    dev, hh, model = "cuda", args.step, str(ROOT / "checkpoints/pi05_droid_vllm")
    m, vits = Pi05Torch(model, device=dev, dtype=torch.float32), [int(x) for x in args.vit.split(",")]
    W, at = m.w, torch.arange(512, device=dev).float()
    comp = PromptIds(model).tok

    def layers(x, a, b):
        for i in range(a, b):
            x = m._vision_layer(i, x)
        return x

    def embed0(img):
        q = "vision_tower.vision_model.embeddings."
        x = F.conv2d(img.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0, W[q + "patch_embedding.weight"], W[q + "patch_embedding.bias"], stride=14)
        return x.flatten(2).transpose(1, 2) + W[q + "position_embedding.weight"]

    def actions(x, k, ids, eps):
        q, x = "vision_tower.vision_model.post_layernorm.", layers(x, k, m.VL)
        tok = m.lin(F.layer_norm(x, (x.shape[-1],), W[q + "weight"], W[q + "bias"], 1e-6), "multi_modal_projector", True)
        h, pos, valid, _, pos0 = assemble(m, tok.view(1, 512, -1), at, None, ids)
        return m.sample(m.prefix(h, pos, valid), valid, pos0, eps, "euler10")[..., :8].float()

    items = eval_pairs(args.data, model, args.frames, args.per_kind, perturb_old=False, predict=True)
    gen, gen2 = (torch.Generator(device=dev).manual_seed(k) for k in (4321, 8765))
    out, t0, odd, moved = {}, time.time(), 0, []

    def put(name, x):
        out.setdefault(name, []).append(x[0, :, :8].float().cpu().numpy())

    for n, it in enumerate(items):
        b = to_device(collate([it]), dev)
        eps, other = (torch.randn(1, args.samples, m.horizon, m.action_dim, device=dev, generator=g) for g in (gen, gen2))
        so, sn = {0: embed0(b["old"][0])}, {0: embed0(b["new"][0])}
        for k0, k1 in zip([0] + vits, vits + [m.VL]):
            so[k1], sn[k1] = layers(so[k0], k0, k1) if k1 > k0 else so[k0], layers(sn[k0], k0, k1) if k1 > k0 else sn[k0]
        L, ids = m.VL, b["ids"]
        put("ref_same_noise", actions(sn[L], L, b["ids_new"], eps))
        put("ref", actions(sn[L], L, b["ids_new"], other))
        put("old", actions(so[L], L, ids, torch.roll(eps, 1, dims=2))[:, :, 1:])
        here = actions(so[L], L, ids, eps)
        put("earlier frame, same rows", here)
        # the state entries that are not as predicted, one at a time
        v_new, v_pred = (discretize_state(np.asarray(it[k], np.float64)).tolist() for k in ("s_new", "s_pred"))
        chunks = [comp.value_tokens[v] for v in v_pred]
        head = list(ids[0])[: len(ids[0]) - len(comp.tail) - sum(map(len, chunks))]
        state = torch.zeros_like(here)
        join = lambda c: head + [x for y in c for x in y] + comp.tail  # noqa: E731
        if join(chunks) != list(ids[0]) or join([comp.value_tokens[v] for v in v_new]) != list(b["ids_new"][0]):
            odd += 1  # a value on a bin's edge, or a truncated prompt: no state terms for this frame
        else:
            for d in range(8):
                if v_new[d] != v_pred[d]:
                    state += actions(so[L], L, [join([*chunks[:d], comp.value_tokens[v_new[d]], *chunks[d + 1:]])], eps) - here
        moved.append(sum(a != c for a, c in zip(v_new, v_pred)))
        put("state terms alone", here + state)
        full = actions(sn[L], L, ids, eps)
        put("all layers, prepared prompt", full)
        put("all layers, prepared prompt + state terms", full + state)
        for k in vits:
            d = (actions(so[k] + hh * (sn[k] - so[k]), k, ids, eps) - actions(so[k] - hh * (sn[k] - so[k]), k, ids, eps)) / (2 * hh)
            put(f"linear from vit {k}", here + d)
            put(f"linear from vit {k} + state terms", here + d + state)
        if n % 16 == 0:
            print(f"{n + 1}/{len(items)} {time.time() - t0:.0f} s", flush=True)
    print(f"state entries not as predicted: {np.mean(moved):.2f} of 8 on average; frames without state terms: {odd}", flush=True)
    np.savez_compressed(args.out, kind=np.asarray([it["kind"] for it in items]), episode=np.asarray([it["episode"] for it in items]),
                        **{"arm: " + k: np.stack(v).astype(np.float32) for k, v in out.items()})
    analyse(args.out)


if __name__ == "__main__":
    main()
