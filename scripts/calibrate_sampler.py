"""Fit few-step flow schedules (pi05_vllm/sampler.py) to the 10-step sampler on DROID dev frames (GPU).

  scripts/gpu_run.sh python scripts/calibrate_sampler.py [--fit-frames 256] [--eval-frames 128]

Update rule: x_{k+1} = x_k + h_k [v_k + beta_k (v_k - v_{k-1})] on 1 = t_0 > t_1 (> t_2) > 0, h_k = t_{k+1} - t_k.
Objective: weighted squared distance to the lossless 10-step output from the same noise, relative to the weighted
norm of that output; weight 1 on the 8 executed actions and --tail-weight on the other 7, robot dims 0-7 only (the
codec drops the 24 padding dims). For fixed earlier parameters the last beta has a closed form (the output is
a + beta * b), so the search runs over t_1 (K = 2) or (t_1, t_2, beta_1) (K = 3): a grid, then a local refinement
on all fit samples. Velocities shared by candidates (v(x_0, 1), v(x_1, t_1)) are computed once per sample.

Samples: --fit-frames frames x --fit-noises noises, then held-out --eval-frames x --eval-noises (whole episodes on
either side). Every candidate is evaluated with the expert's own step kernels, one CUDA graph per timestep, and
the same update ops as Pi05ActionExpert.denoise; euler10 through this harness must reproduce the fast lane
exactly (checked). The fits are then re-run end to end through fast lanes (infer_many) and must match.
Writes results/sampler_fits.json (fit2, fit3) and results/phase3_sampler.json.
"""

from __future__ import annotations

import argparse
import itertools
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench._phase0_common import Results, guarded  # noqa: E402

EXEC_STEPS, ROBOT_DIMS = 8, 8


def f32(t: float) -> float:
    return float(np.float32(t))


class StepRunner:
    """v(x, t) with the expert's fused step kernels: one CUDA graph per distinct timestep t, replayed on the prefix
    K/V the fast lane left in the stash (positions / slot offset / attention length are device tensors it set)."""

    def __init__(self, fast):
        import torch

        self.torch = torch
        self.fast, self.expert, self.pooler = fast, fast.expert, fast.pooler
        dev = fast.device
        self.x = torch.zeros(fast.horizon, fast.action_dim, dtype=torch.float32, device=dev)
        self.v = torch.zeros(fast.horizon, fast.action_dim, dtype=torch.bfloat16, device=dev)
        self.graphs: dict[float, object] = {}
        self.tables: dict[float, object] = {}
        self.pool = None

    def _body(self):
        self.v.copy_(self.expert.step(self.x, 0, self.pooler.positions, self.fast.slot_len))

    def graph(self, t: float):
        torch = self.torch
        t = f32(t)
        if t not in self.graphs:
            table = self.expert.producers.table((t,), self.expert.ada_table.device, self.expert.ada_table.dtype)
            prev = self.expert.ada_table
            self.expert.ada_table = table  # step() reads ada_table[0] at capture time
            try:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._body()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                if self.pool is None:
                    self.pool = torch.cuda.graph_pool_handle()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                    self._body()
                torch.cuda.synchronize()
            finally:
                self.expert.ada_table = prev
            self.graphs[t], self.tables[t] = g, table
        return self.graphs[t]

    def __call__(self, x, t: float):
        self.x.copy_(x)
        self.graph(t).replay()
        return self.v.clone()


def run_schedule(runner: StepRunner, sched, x0):
    """Pi05ActionExpert.denoise op for op, with the runner's step graphs."""
    torch = runner.torch
    x, v_prev = x0, None
    for k in range(sched.num_steps):
        v = runner(x, sched.times[k])
        h, beta = sched.steps[k], sched.betas[k]
        if beta == 0.0:
            x = x + h * v
        else:
            x = torch.add(x, v, alpha=h * (1.0 + beta))
            x.add_(v_prev, alpha=-h * beta)
        v_prev = v
    return x


class Accum:
    """Per candidate c: sums over samples of ||W r||^2, <W r, W b>, ||W b||^2 with r = x_ref - a_c, so that the
    loss at the optimal last beta is S_rr - S_rb^2 / S_bb, and the sum of ||W x_ref||^2 for normalisation."""

    def __init__(self, torch, device, keys):
        self.torch = torch
        self.keys = list(keys)
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.s = torch.zeros(len(self.keys), 3, dtype=torch.float64, device=device)

    def add(self, key, w, x_ref, a, b):
        r = (x_ref - a) * w
        bw = b * w
        i = self.index[key]
        self.s[i, 0] += (r * r).sum(dtype=self.torch.float64)
        self.s[i, 1] += (r * bw).sum(dtype=self.torch.float64)
        self.s[i, 2] += (bw * bw).sum(dtype=self.torch.float64)

    def solve(self, ref_norm: float) -> list[tuple]:
        s = self.s.cpu().numpy()
        out = []
        for k, (rr, rb, bb) in zip(self.keys, s):
            beta = rb / bb if bb > 0 else 0.0
            out.append((float(rr - rb * beta) / ref_norm, k, float(beta)))
        return sorted(out, key=lambda r: r[0])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--fit-frames", type=int, default=256)
    p.add_argument("--fit-noises", type=int, default=16)
    p.add_argument("--coarse-frames", type=int, default=64, help="K = 3 grid on this many fit frames")
    p.add_argument("--coarse-noises", type=int, default=8)
    p.add_argument("--eval-frames", type=int, default=128)
    p.add_argument("--eval-noises", type=int, default=8)
    p.add_argument("--tail-weight", type=float, default=0.1)
    p.add_argument("--out", default=str(ROOT / "results/phase3_sampler.json"))
    p.add_argument("--no-save", action="store_true", help="do not write results/sampler_fits.json")
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    res = Results(args.out)
    res.put(["args"], vars(args))
    guarded(res, ["status"], lambda: run(res, args) or "ok")
    print("wrote", args.out)


def run(res: Results, args) -> None:
    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.sampler import euler, grid, save_fit
    from pi05_vllm.samples import client_side, droid_frames

    torch.set_grad_enabled(False)  # the expert's parameters require grad: without this the runner's static v does too
    t_start = time.time()
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    ref = Pi05FastPath.from_llm(llm)
    policy = FastDroidPolicy(ref, codec)
    dev = ref.device
    runner = StepRunner(ref)

    # Frames: whole episodes on each side of the fit / eval split (the npz holds 4 consecutive frames per episode).
    with np.load(args.data) as z:
        sources = [str(s) for s in z["source"]]
    frames = droid_frames(args.data)
    episode = [s.split("@")[0] for s in sources]
    order = list(dict.fromkeys(episode))
    fit_eps = set()
    for e in order:
        if sum(ep in fit_eps for ep in episode) >= args.fit_frames:
            break
        fit_eps.add(e)
    fit_idx = [i for i, e in enumerate(episode) if e in fit_eps][: args.fit_frames]
    eval_idx = [i for i, e in enumerate(episode) if e not in fit_eps][: args.eval_frames]
    prepped = {i: policy.prepare(client_side(frames[i])) for i in fit_idx + eval_idx}
    ref.capture(sorted({len(ids) for _, ids in prepped.values()}))
    res.put(["data"], {"fit_frames": len(fit_idx), "fit_episodes": len(fit_eps), "eval_frames": len(eval_idx),
                       "eval_episodes": len({episode[i] for i in eval_idx}), "source": args.data})

    w = torch.zeros(ref.horizon, ref.action_dim, dtype=torch.float32, device=dev)
    w[:, :ROBOT_DIMS] = args.tail_weight
    w[:EXEC_STEPS, :ROBOT_DIMS] = 1.0

    def noises_for(i: int, n: int) -> np.ndarray:
        return np.random.default_rng(20_000 + i).standard_normal((n, ref.horizon, ref.action_dim)).astype(np.float32)

    def frame_samples(i: int, n: int):
        """10-step references for frame i (also leaves its prefix K/V in the stash for the runner)."""
        imgs, ids = prepped[i]
        nz = noises_for(i, n)
        x_ref = ref.infer_many(imgs, ids, nz)
        return torch.from_numpy(nz).to(dev), torch.from_numpy(x_ref).to(dev)

    # ---------------------------------------------------------------- harness check: euler10 == the fast lane
    def harness_check():
        i = eval_idx[0]
        x0, x_ref = frame_samples(i, 2)
        got = torch.stack([run_schedule(runner, euler(10), x0[s]) for s in range(2)])
        return {"bitexact": bool(torch.equal(got, x_ref)), "max_abs": float((got - x_ref).abs().max())}

    guarded(res, ["harness_euler10_vs_fast_lane"], harness_check)

    # ---------------------------------------------------------------- pass 1: K = 2 grid, K = 3 coarse grid
    t2_grid = [f32(t) for t in np.arange(0.05, 0.951, 0.05)]
    t3_t1 = [f32(t) for t in np.arange(0.40, 0.901, 0.05)]
    beta1_grid = [-0.2, 0.0, 0.2, 0.4, 0.6]
    keys3 = [(a, b, c) for a in t3_t1 for b in [f32(t) for t in np.arange(0.05, a - 0.0499, 0.05)] for c in beta1_grid]
    acc2 = Accum(torch, dev, t2_grid)
    acc3 = Accum(torch, dev, keys3)
    norms = torch.zeros(2, dtype=torch.float64, device=dev)  # sum ||W x_ref||^2: all fit samples, coarse subset
    t0 = time.time()
    for fi, i in enumerate(fit_idx):
        x0s, refs = frame_samples(i, args.fit_noises)
        for s in range(args.fit_noises):
            x0, xr = x0s[s], refs[s]
            nr = ((xr * w) ** 2).sum(dtype=torch.float64)
            norms[0] += nr
            coarse = fi < args.coarse_frames and s < args.coarse_noises
            if coarse:
                norms[1] += nr
            v0 = runner(x0, 1.0)
            v1_cache = {}
            for t1 in sorted(set(t2_grid) | (set(t3_t1) if coarse else set())):
                x1 = x0 + (t1 - 1.0) * v0
                v1 = runner(x1, t1)
                v1_cache[t1] = (x1, v1)
                if t1 in acc2.index:  # K = 2: x2 = (x1 - t1 v1) + beta (t1 (v0 - v1))
                    acc2.add(t1, w, xr, x1 - t1 * v1.float(), t1 * (v0.float() - v1.float()))
            if coarse:
                for t1, t2, b1 in keys3:
                    x1, v1 = v1_cache[t1]
                    h1 = t2 - t1
                    x2 = x1 + h1 * v1 if b1 == 0.0 else x1 + h1 * ((1.0 + b1) * v1.float() - b1 * v0.float())
                    v2 = runner(x2, t2)
                    acc3.add((t1, t2, b1), w, xr, x2 - t2 * v2.float(), t2 * (v1.float() - v2.float()))
    ref_norm = {"fit": float(norms[0]), "coarse": float(norms[1])}
    best2 = acc2.solve(ref_norm["fit"])
    best3 = acc3.solve(ref_norm["coarse"])
    res.put(["pass1"], {"seconds": round(time.time() - t0, 1),
                        "k2_top": [{"rel_sq": round(l, 6), "t1": k, "beta1": round(b, 4)} for l, k, b in best2[:5]],
                        "k3_top": [{"rel_sq": round(l, 6), "t1": k[0], "t2": k[1], "beta1": k[2], "beta2": round(b, 4)}
                                   for l, k, b in best3[:5]],
                        "graphs": len(runner.graphs)})

    # ---------------------------------------------------------------- pass 2: local refinement on all fit samples
    _, t1c, _ = best2[0]
    ref2 = sorted({f32(min(max(t1c + d, 0.02), 0.98)) for d in (-0.025, -0.0125, 0.0, 0.0125, 0.025)})
    _, (a3, b3, c3), _ = best3[0]
    ref3 = sorted({(f32(min(max(a3 + da, 0.1), 0.95)), f32(min(max(b3 + db, 0.02), a3 + da - 0.02)), round(c3 + dc, 4))
                   for da, db, dc in itertools.product((-0.025, 0.0, 0.025), (-0.025, 0.0, 0.025), (-0.1, 0.0, 0.1))})
    acc2r, acc3r = Accum(torch, dev, ref2), Accum(torch, dev, ref3)
    t0 = time.time()
    for i in fit_idx:
        x0s, refs = frame_samples(i, args.fit_noises)
        for s in range(args.fit_noises):
            x0, xr = x0s[s], refs[s]
            v0 = runner(x0, 1.0)
            v1s = {}
            for t1 in sorted(set(ref2) | {k[0] for k in ref3}):
                x1 = x0 + (t1 - 1.0) * v0
                v1s[t1] = (x1, runner(x1, t1))
            for t1 in ref2:
                x1, v1 = v1s[t1]
                acc2r.add(t1, w, xr, x1 - t1 * v1.float(), t1 * (v0.float() - v1.float()))
            for t1, t2, b1 in ref3:
                x1, v1 = v1s[t1]
                h1 = t2 - t1
                x2 = x1 + h1 * v1 if b1 == 0.0 else x1 + h1 * ((1.0 + b1) * v1.float() - b1 * v0.float())
                v2 = runner(x2, t2)
                acc3r.add((t1, t2, b1), w, xr, x2 - t2 * v2.float(), t2 * (v1.float() - v2.float()))
    l2, t1_2, beta_2 = acc2r.solve(ref_norm["fit"])[0]
    l3, (t1_3, t2_3, beta1_3), beta2_3 = acc3r.solve(ref_norm["fit"])[0]
    fit2 = grid([1.0, t1_2], [0.0, beta_2], name="fit2")
    fit3 = grid([1.0, t1_3, t2_3], [0.0, beta1_3, beta2_3], name="fit3")
    res.put(["pass2"], {"seconds": round(time.time() - t0, 1), "fit2": {**fit2.to_json(), "fit_rel_sq": round(l2, 6)},
                        "fit3": {**fit3.to_json(), "fit_rel_sq": round(l3, 6)}})

    # ---------------------------------------------------------------- held-out evaluation
    candidates = {"euler2": euler(2), "euler3": euler(3), "euler5": euler(5), "fit2": fit2, "fit3": fit3}
    t0 = time.time()
    num = {k: 0.0 for k in candidates}
    den = 0.0
    per_sample = {k: [] for k in candidates}
    for i in eval_idx:
        x0s, refs = frame_samples(i, args.eval_noises)
        nr = ((refs * w) ** 2).sum(dim=(1, 2), dtype=torch.float64)  # [noises]
        d = {name: torch.stack([(((run_schedule(runner, sched, x0s[s]) - refs[s]) * w) ** 2).sum(dtype=torch.float64)
                                for s in range(args.eval_noises)]) for name, sched in candidates.items()}
        nr_h = nr.cpu().numpy()  # one sync per frame
        den += float(nr_h.sum())
        for name in candidates:
            d_h = d[name].cpu().numpy()
            num[name] += float(d_h.sum())
            per_sample[name].extend(np.sqrt(d_h / np.maximum(nr_h, 1e-12)).tolist())
    evaluation = {name: {"rel_rms": round(float(np.sqrt(num[name] / den)), 5),
                         "per_sample_rel_p50": round(float(np.median(per_sample[name])), 5),
                         "per_sample_rel_p90": round(float(np.percentile(per_sample[name], 90)), 5)}
                  for name in candidates}
    res.put(["eval"], {"seconds": round(time.time() - t0, 1), "samples": len(per_sample["fit2"]), **evaluation})

    # ---------------------------------------------------------------- save, then re-check end to end
    if not args.no_save:
        meta = {"fitted_on": args.data, "fit_frames": len(fit_idx), "fit_noises": args.fit_noises,
                "tail_weight": args.tail_weight, "eval_rel_rms": None}
        for name, sched in (("fit2", fit2), ("fit3", fit3)):
            save_fit(sched, {**meta, "eval_rel_rms": evaluation[name]["rel_rms"]})

    def end_to_end():
        out = {}
        for name, sched in (("fit2", fit2), ("fit3", fit3)):
            lane = Pi05FastPath.from_llm(llm, lossy=f"schedule={name}") if not args.no_save else None
            if lane is None:
                return "skipped (--no-save)"
            same, worst = 0, 0.0
            for i in eval_idx[:8]:
                imgs, ids = prepped[i]
                nz = noises_for(i, 4)
                got = lane.infer_many(imgs, ids, nz)
                ref.infer(imgs, ids, noise=nz[0])  # the runner reads the lossless lane's staging (slot_len)
                x0s = torch.from_numpy(nz).to(dev)
                want = torch.stack([run_schedule(runner, sched, x0s[s]) for s in range(4)]).cpu().numpy()
                same += int(np.array_equal(got, want))
                worst = max(worst, float(np.abs(got - want).max()))
            out[name] = {"frames_bitexact": same, "of": 8, "max_abs": worst}
        return out

    guarded(res, ["end_to_end"], end_to_end)
    res.put(["total_seconds"], round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
