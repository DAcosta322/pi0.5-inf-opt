#!/usr/bin/env python
"""Does any graph of the derivative lane read memory it did not write? (2026-12-19: bench/lane_repro.py found that compiling the Numba change
check at the lane's construction moves J: h1, the Gram matrix and u are bitwise equal, J and so lin1 are not; the bf16 graph `one` agrees,
the FP8 prefix backward `two` does not, and the first prepare of a process differs least.) Before each prepare() and call(), every free
block of the CUDA caching allocator is filled with 0xFF bytes (NaN in fp32, bf16 and E4M3) - only the graph pools, only the ordinary pool,
or both; a graph that writes what it reads is unaffected. Then NaNs are looked for at each stage. Run with expandable segments off (free
blocks of an expandable segment may be unmapped).
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False python bench/lane_poison.py --out results/check/poison.json"""
import argparse
import json
import pathlib
import sys

import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser()
p.add_argument("--frames", default="0,3")
p.add_argument("--samples", type=int, default=2)
p.add_argument("--out", required=True)
a = p.parse_args()
import torch
from pi05_train.train_bridge import eval_pairs
from pi05_vllm.derivative_lane import DerivativeLane
from pi05_vllm.engine import make_llm
from pi05_vllm.fastpath import Pi05FastPath
from scripts.r1_sample import SEEDS


class Raw:
    def __init__(self, addr, size):
        self.__cuda_array_interface__ = {"shape": (size,), "typestr": "|u1", "data": (addr, False), "version": 3}


def poison(which: str) -> dict:
    """Fill the free blocks of the chosen pools with 0xFF; returns the bytes filled per pool kind."""
    torch.cuda.synchronize()
    done = {"pools": 0, "ordinary": 0}
    for seg in torch.cuda.memory._snapshot()["segments"]:
        kind = "ordinary" if tuple(seg.get("segment_pool_id", (0, 0))) == (0, 0) else "pools"
        if which not in ("all", kind):
            continue
        for b in seg["blocks"]:
            if b["state"] == "inactive" and b["size"] > 0:
                torch.as_tensor(Raw(b["address"], b["size"]), device="cuda").fill_(255)
                done[kind] += b["size"]
    torch.cuda.synchronize()
    return done


nan = lambda t: bool(torch.isnan(t.float()).any()) if torch.is_tensor(t) else bool(np.isnan(np.asarray(t, np.float64)).any())  # noqa: E731
model, data = str(ROOT / "checkpoints/pi05_droid_vllm"), str(ROOT / "data/droid101_dev.npz")
full = Pi05FastPath.from_llm(make_llm(model, gpu_memory_utilization=0.2), lossy="weights=q1v,kernels=best,schedule=euler10")
lane = DerivativeLane(full, str(ROOT / "checkpoints/i7"), ranks=8, cap=0.0)
items = eval_pairs(data, model, 512, 128, perturb_old=True, predict=True)
frames = [int(x) for x in a.frames.split(",")]
res = {"rows": []}
for mode in ("none", "pools", "ordinary", "all", "none"):
    for f in frames:
        it = items[f]
        eps = np.random.default_rng((SEEDS["B"], f)).standard_normal((a.samples, full.horizon, full.action_dim), dtype=np.float32)
        for k in range(a.samples):
            filled = poison(mode) if mode != "none" else {}
            lane.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], eps[k])
            torch.cuda.synchronize()
            row = {"mode": mode, "frame": f, "sample": k, "filled": filled, "x_old": nan(lane.x_old), "h1": nan(lane.h1), "gram": nan(lane.gram),
                   "cond": nan(lane.cond), "u": nan(lane.u), "J": nan(lane.J), "J_sum": float(lane.J.double().abs().sum())}
            if mode != "none":
                poison(mode)
            out = lane.call(it["new"], it["s_new"])
            torch.cuda.synchronize()
            row.update(coef=nan(lane.coef), actions=nan(out), coef_sum=float(lane.coef.double().abs().sum()))
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
