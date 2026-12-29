#!/usr/bin/env python
"""Is the lane's J wrong, or only as precise as its FP8 backward allows? (2026-12-19: J depends on the process's history - which prompt
length was captured first, and when Numba compiled - and the graph's J differs from the same computation outside the graphs by 0.5% in
sum |J|; no graph reads free memory, bench/lane_poison.py.) In one process, on dev frame 0 (bridge arm, samples 0 and 1, a call between):
  - the graph's J against the same forward and backward run outside the graphs on the same inputs (h1, x_t, ids, u)
  - that eager computation twice (is it deterministic?)
  - eager with one element of h1 moved by one bf16 step, or one entry of x_t by one fp32 step (how far does a last-bit change carry?)
Each comparison: max |difference| over max |J|, the relative change of sum |J|, and the share of entries that differ.
  python bench/lane_sensitivity.py --out results/check/sensitivity.json"""
import argparse
import json
import pathlib
import sys

import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser()
p.add_argument("--frame", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
import torch
from pi05_train.train_bridge import eval_pairs
from pi05_vllm.derivative_lane import DerivativeLane
from pi05_vllm.engine import make_llm
from pi05_vllm.fastpath import Pi05FastPath
from scripts.r1_sample import SEEDS

model, data = str(ROOT / "checkpoints/pi05_droid_vllm"), str(ROOT / "data/droid101_dev.npz")
full = Pi05FastPath.from_llm(make_llm(model, gpu_memory_utilization=0.2), lossy="weights=q1v,kernels=best,schedule=euler10")
lane = DerivativeLane(full, str(ROOT / "checkpoints/i7"), ranks=8, cap=0.0)
items = eval_pairs(data, model, 512, 128, perturb_old=True, predict=True)
it = items[a.frame]
eps = np.random.default_rng((SEEDS["B"], a.frame)).standard_normal((2, full.horizon, full.action_dim), dtype=np.float32)
vjp = lane.vjp


@torch.inference_mode()
def eager(h1, x_t, u):
    with lane.full._kernels():
        f = vjp.forward(h1.view(2, 256, 1152), torch.tensor(it["ids"], device=lane.dev), x_t)
        kv, _ = vjp.expert_backward(f, lane.C, cond=True)
        gram = vjp.gram(kv)
        few = [tuple(torch.einsum("or,o...->r...", u.to(t.dtype), t) for t in pair) for pair in kv]
        return vjp.prefix_backward(f, few).flatten(1).float(), gram.float()


def cmp(x, y):
    d = (x - y).abs()
    return {"max_rel": float(d.max() / y.abs().max()), "sum_rel": float((x.abs().sum() - y.abs().sum()) / y.abs().sum()),
            "share_differ": float((d > 0).float().mean())}


res = {"frame": a.frame}
for k in range(2):
    lane.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], eps[k])
    torch.cuda.synchronize()
    h1, x_t, u, J, gram = lane.h1.clone(), lane.x_t.clone(), lane.u.clone(), lane.J.clone(), lane.gram.clone()
    Je, ge = eager(h1, x_t, u)
    Je2, _ = eager(h1, x_t, u)
    h1p = h1.clone()
    h1p.view(-1)[12345] = torch.nextafter(h1p.view(-1)[12345].float(), torch.tensor(float("inf"), device=h1.device)).to(h1.dtype)
    if h1p.view(-1)[12345] == h1.view(-1)[12345]:  # bf16: one step up by hand
        h1p.view(torch.int16).view(-1)[12345] += 1
    Jh, _ = eager(h1p, x_t, u)
    xp = x_t.clone()
    xp.view(-1)[7] = torch.nextafter(xp.view(-1)[7], torch.tensor(float("inf"), device=xp.device))
    Jx, _ = eager(h1, xp, u)
    res[f"sample{k}"] = {"graph_vs_eager": cmp(J, Je), "gram_graph_vs_eager": cmp(gram, ge), "eager_vs_eager": cmp(Je2, Je),
                         "h1_one_step": cmp(Jh, Je), "x_t_one_step": cmp(Jx, Je)}
    print(k, json.dumps(res[f"sample{k}"]), flush=True)
    lane.call(it["new"], it["s_new"])
pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
