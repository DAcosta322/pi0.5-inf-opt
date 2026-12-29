#!/usr/bin/env python
"""Does the derivative lane give the same numbers run to run, and does it reproduce job dr1_i7's samples? (2026-12-19: bench/lane_equal.py
found today's lane's lin1 0.0044 off on 4 dev frames, base exact.) As scripts/r1_sample_derivative_lane.py (bridge, shard 0/3, the first
--limit frames, 64 samples, the same noise), --reps times in one process, with today's lane (--impl new) or the one committed at 5bbda6c
(--impl head, bench/_lane_head.py). Also, for sample 0 of each frame, a checksum of every stage: h1, the Gram matrix, u, J, coef.
  python bench/lane_repro.py --impl new --out results/check/repro_new.json"""
import argparse
import json
import pathlib
import sys

import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser()
p.add_argument("--impl", choices=("new", "head", "new-oldbodies", "new-nowarm", "new-oldorder"), required=True,
               help="new-oldbodies: the call and first-layer graphs as at 5bbda6c (no norms); new-nowarm: no change.warm(); "
                    "new-oldorder: prepare() in 5bbda6c's order (first layers after infer, blocking copies)")
p.add_argument("--limit", type=int, default=4)
p.add_argument("--reps", type=int, default=2)
p.add_argument("--samples", type=int, default=64)
p.add_argument("--saved", default=str(ROOT / "results/r1_lane_i7_bridge_s0.npz"))
p.add_argument("--out", required=True)
a = p.parse_args()
import torch
from pi05_train.train_bridge import eval_pairs
from pi05_vllm.engine import make_llm
from pi05_vllm.fastpath import Pi05FastPath
from scripts.r1_sample import SEEDS
if a.impl == "head":
    sys.path.insert(0, str(ROOT / "bench"))
    from _lane_head import DerivativeLane
else:
    from pi05_vllm import change
    from pi05_vllm import derivative_lane as dl
    DerivativeLane = dl.DerivativeLane
    if a.impl == "new-nowarm":
        change.warm = lambda: None
    elif a.impl == "new-oldbodies":
        class DerivativeLane(dl.DerivativeLane):  # noqa: F811
            def _first_body(self):
                self.h1.copy_(self._hidden())

            def _call_body(self):
                self.coef.copy_(torch.mv(self.J, (self._hidden().float() - self.h1.float()).view(-1)))
    elif a.impl == "new-oldorder":
        import time as _time

        class DerivativeLane(dl.DerivativeLane):  # noqa: F811
            @torch.inference_mode()
            def prepare(self, images_u8, token_ids, s_old, s_pred, noise, *, seq=None, t_capture=None, key=None):
                ids, one, two = self.warm(len(token_ids))
                noise = np.asarray(noise, np.float32)
                x_old = self.full.infer(images_u8, token_ids, noise=noise)
                self._put(images_u8)
                self.g_hidden.replay()
                self.x_t.copy_(torch.from_numpy(((1.0 - self.t) * x_old + self.t * noise).astype(np.float32)))
                ids.copy_(torch.tensor(token_ids))
                one.replay()
                u = np.linalg.eigh(self.gram.double().cpu().numpy())[1][:, ::-1][:, : self.r].astype(np.float32).copy()
                self.u.copy_(torch.from_numpy(u))
                two.replay()
                self.U, self.x_old, self.base = u, x_old.copy(), x_old[: dl.ROWS, :8].copy()
                self.s_pred, self.s_old = np.asarray(s_pred, np.float32), np.asarray(s_old, np.float32)
                if self.extra is not None:
                    g = self.cond.cpu().numpy()
                    self.by_state, self.by_none = g @ self.extra["enc.2.weight"], g @ self.extra["enc.2.bias"]
                self.rows = [change.content_rows(x) for x in images_u8]
                self.sharp_old = change.sharpness(images_u8, self.rows)
                torch.cuda.synchronize()
                self.h1n = self.h1_norm.cpu().numpy()
                self.prep_seq, self.prep_t, self.prep_key = seq, t_capture, key
                self.prepared_at = _time.perf_counter()
model, data = str(ROOT / "checkpoints/pi05_droid_vllm"), str(ROOT / "data/droid101_dev.npz")
full = Pi05FastPath.from_llm(make_llm(model, gpu_memory_utilization=0.2), lossy="weights=q1v,kernels=best,schedule=euler10")
lane = DerivativeLane(full, str(ROOT / "checkpoints/i7"), ranks=8, cap=0.0)
items = eval_pairs(data, model, 512, 128, perturb_old=True, predict=True)
todo = list(range(len(items)))[0::3][: a.limit]
saved = np.load(a.saved)
pos = {int(i): k for k, i in enumerate(saved["index"])}
cs = lambda t: float(t.double().abs().sum()) if torch.is_tensor(t) else float(np.abs(np.asarray(t, np.float64)).sum())  # noqa: E731
runs, stages = [], []
for rep in range(a.reps):
    base, lin, st = [], [], []
    for f in todo:
        it = items[f]
        eps = np.random.default_rng((SEEDS["B"], f)).standard_normal((a.samples, full.horizon, full.action_dim), dtype=np.float32)
        b, d = np.zeros((2, a.samples, full.horizon, 8), np.float32)
        for k in range(a.samples):
            lane.prepare(it["old"], it["ids"], it["s_old"], it["s_pred"], eps[k])
            b[k] = lane.x_old[:, :8]
            if k == 0:
                torch.cuda.synchronize()
                st.append({"h1": cs(lane.h1), "gram": cs(lane.gram), "u": cs(lane.u), "J": cs(lane.J)})
            d[k, :8] = lane.call(it["new"], it["s_new"]) - b[k, :8]
            if k == 0:
                st[-1]["coef"] = cs(lane.coef)
        base.append(b)
        lin.append(d)
    runs.append((np.stack(base), np.stack(lin)))
    stages.append(st)
res = {"impl": a.impl, "frames": todo, "stages": stages}
rows = [pos[f] for f in todo]
for r, (b, d) in enumerate(runs):
    sb, sl = saved["base"][rows][:, : a.samples], saved["lin1"][rows][:, : a.samples]
    res[f"rep{r}_vs_saved"] = {"base_equal": bool(np.array_equal(b, sb)), "lin1_equal": bool(np.array_equal(d, sl)),
                               "lin1_max_diff": float(np.abs(d - sl).max()),
                               "samples_differing": [int((np.abs(d[i] - sl[i]).reshape(len(d[i]), -1).max(1) > 0).sum()) for i in range(len(d))]}
    if r:
        res[f"rep{r}_vs_rep0"] = {"base_equal": bool(np.array_equal(b, runs[0][0])), "lin1_equal": bool(np.array_equal(d, runs[0][1])),
                                  "lin1_max_diff": float(np.abs(d - runs[0][1]).max())}
np.savez(a.out.replace(".json", ".npz"), base=runs[0][0], lin1=runs[0][1], index=np.asarray(todo))
pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
