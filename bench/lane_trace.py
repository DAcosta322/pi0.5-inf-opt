#!/usr/bin/env python
"""Where does the derivative's backward pass differ between two processes? (2026-12-19: compiling the Numba change check before the lane's
first prepare moves J, with h1, the Gram matrix and u bitwise equal, and no graph reads memory it did not write: bench/lane_poison.py.)
One prepare() as a run makes it (frame 3 of dev's bridge arm, sample 0; this compiles and captures everything), then the forward, the
expert backward and the prefix backward again outside the graphs, on the same inputs, with every compiled op, FP8 product, quantisation and
plain op in fast_vjp.py logged (output checksums, in call order). Two processes, with and without the compile, compared entry by entry:
  python bench/lane_trace.py --warm yes --out results/check/trace_warm.json"""
import argparse
import json
import pathlib
import sys

import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser()
p.add_argument("--warm", choices=("yes", "no"), required=True)
p.add_argument("--frame", type=int, default=3)
p.add_argument("--out", required=True)
a = p.parse_args()
import torch
from pi05_vllm import change
if a.warm == "no":
    change.warm = lambda: None
import pi05_train.fast_vjp as fv
import pi05_vllm.ops.vit_kernels as vk
from pi05_train.train_bridge import eval_pairs
from pi05_vllm.derivative_lane import DerivativeLane
from pi05_vllm.engine import make_llm
from pi05_vllm.fastpath import Pi05FastPath
from scripts.r1_sample import SEEDS

record = []


def cs(t):
    t = t.detach().double()
    return [float(t.abs().sum()), float(t.sum()), list(t.shape)]


def rec(name, fn):
    def wrapped(*args, **kw):
        out = fn(*args, **kw)
        outs = out if isinstance(out, (tuple, list)) else (out,)
        torch.cuda.synchronize()
        record.append([name] + [cs(o) for o in outs if torch.is_tensor(o)])
        return out
    return wrapped


model, data = str(ROOT / "checkpoints/pi05_droid_vllm"), str(ROOT / "data/droid101_dev.npz")
full = Pi05FastPath.from_llm(make_llm(model, gpu_memory_utilization=0.2), lossy="weights=q1v,kernels=best,schedule=euler10")
lane = DerivativeLane(full, str(ROOT / "checkpoints/i7"), ranks=8, cap=0.0)
items = eval_pairs(data, model, 512, 128, perturb_old=True, predict=True)
it = items[a.frame]
eps = np.random.default_rng((SEEDS["B"], a.frame)).standard_normal((1, full.horizon, full.action_dim), dtype=np.float32)
lane.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], eps[0])
torch.cuda.synchronize()
record.append(["inputs", cs(lane.h1), cs(lane.x_t), cs(lane.u), cs(lane.C) if torch.is_tensor(lane.C) else None])
record.append(["graph_J", cs(lane.J)])
vjp = lane.vjp
for k in fv.OPS:
    setattr(vjp.ops, k, rec(k, getattr(vjp.ops, k)))
vjp._times = rec("_times", vjp._times)
for k in ("rms_back", "rotate", "attend", "attend_back"):
    if hasattr(fv, k):
        setattr(fv, k, rec("fv." + k, getattr(fv, k)))
for k in ("token_quant", "vit_gemm"):
    setattr(vk, k, rec("vk." + k, getattr(vk, k)))
ids = torch.tensor(it["ids"], device=lane.dev)
with torch.inference_mode(), lane.full._kernels():
    record.append(["--- forward"])
    f = vjp.forward(lane.h1.view(2, 256, 1152), ids, lane.x_t)
    record.append(["--- expert backward"])
    kv, cond = vjp.expert_backward(f, lane.C, cond=True)
    record.append(["gram", cs(vjp.gram(kv))])
    few = [tuple(torch.einsum("or,o...->r...", lane.u.to(t.dtype), t) for t in pair) for pair in kv]
    record.append(["few", cs(torch.cat([t.flatten().float() for pair in few for t in pair]))])
    record.append(["--- prefix backward"])
    J = vjp.prefix_backward(f, few).flatten(1)
    record.append(["eager_J", cs(J)])
pathlib.Path(a.out).write_text(json.dumps({"warm": a.warm, "frame": a.frame, "record": record}))
print("entries", len(record), "graph J", record[1][1][:2], "eager J", record[-1][1][:2])
