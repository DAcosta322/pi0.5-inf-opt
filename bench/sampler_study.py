#!/usr/bin/env python
"""Parallel-in-time samplers for the action expert, studied on the CPU (bench/cpu_ref.py).

An expert pass is bound by streaming its weights, so it costs about the same for 15 rows as for 150. Few-step Euler
spends each sequential pass on one timestep; these samplers spend it on every node of openpi's 10-step grid at once and
refine the whole trajectory instead. All of them target the 10-step Euler output from the same noise.

  euler:N      N Euler steps, N passes (euler:10 is the reference)
  picard:P     P passes. Pass 1 evaluates v at t = 1 only; pass p evaluates nodes p-1..9 along the current guess of the
               trajectory, x_k = x_0 - 0.1 * sum_{i<k} v_i. Exact after 10 passes; nodes < p are exact after pass p.
  fit:P        as picard:P, with the linear combinations of all velocities seen so far (for each node of the next guess
               and for the output) fitted by least squares on other episodes, ridge-regularised towards Picard's
  fitz:P       as fit:P, but pass 1 already evaluates all 10 nodes along x = t * x_0 (normalized actions are centred
               on 0, so this is the trajectory to the mean action)
  euler:N:gG    N Euler steps from G x the noise (a wider start offsets the spread few steps lose)
  warp:N:S[:bB][:gG] N sequential steps on openpi's uniform grid warped by t -> S t / (1 + (S - 1) t) (S < 1: finer steps
               near the data end, which keeps more of the sample spread than uniform steps), with velocity extrapolation
               beta B from the second step on (pi05_vllm/sampler.grid; the lane runs it as schedule=warp<N>s<S*100>[b<B*100>])
  ...:s<W>     suffix of fit/fitz: the output's coefficients also pay W times (number of residuals) for the squared mean
               error per action dimension over the fit set's first 8 actions, in seed-std units: the statistic of
               gate R1's mean-shift row (job 1347: parz2 failed it on joints 3 and 7 at about 0.05)

  CUDA_VISIBLE_DEVICES= .venv/bin/python bench/sampler_study.py [--fit-frames 48] [--variants "euler:3;picard:3;..."]

Same frames, noises and statistics as bench/token_study.py (its base_<F>x<S>.npz is the reference), so the numbers of
the two studies compare directly. Fitted coefficients and results go to results/sampler_study/.

  .venv/bin/python bench/sampler_study.py --export results/sampler_study/study_fits.json

copies fitted coefficients to results/parallel_fits.json as schedules par<P> (from fit:P) and parz<P> (from fitz:P), which
the fast lane then accepts as schedule=par3 etc. (pi05_vllm/sampler.ParallelSchedule).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.cpu_ref import IMG_TOKENS, CpuRef, lane_inputs  # noqa: E402

K = 10  # nodes of the reference grid
DIMS = 8  # real DROID action dimensions (the other 24 are padding)


def grid() -> list[float]:
    from pi05_vllm.flow import flow_timesteps

    return flow_timesteps(K)


class Frame:
    """One observation's prefix K/V and its velocity field."""

    def __init__(self, ref: CpuRef, imgs, ids, x0: torch.Tensor):
        self.ref, self.n, self.x0 = ref, len(ids), x0
        h = torch.cat([ref.image_tokens(imgs), ref.text(ids)])
        self.kv = ref.prefix(h, torch.arange(IMG_TOKENS + len(ids)).float())

    def v(self, nodes: list[int], xs: torch.Tensor) -> torch.Tensor:
        """Velocities at grid nodes, one batch = one sequential pass. xs [len(nodes), S, 15, 32] -> same shape."""
        t = grid()
        S = xs.shape[1]
        tt = torch.tensor([t[k] for k in nodes]).repeat_interleave(S)
        return self.ref.velocity(self.kv, self.n, xs.flatten(0, 1), tt).view_as(xs)


def euler(fr: Frame, steps: int, trajectory: bool = False):
    from pi05_vllm.flow import flow_timesteps

    x, xs = fr.x0, [fr.x0]
    for t in flow_timesteps(steps):
        x = x - 1.0 / steps * fr.ref.velocity(fr.kv, fr.n, x, torch.full((len(x),), t))
        xs.append(x)
    return torch.stack(xs) if trajectory else x


def picard(fr: Frame, passes: int) -> torch.Tensor:
    v = fr.v([0], fr.x0[None]).expand(K, *fr.x0.shape).clone()  # v_i for every node: the first pass's everywhere
    for p in range(1, passes):
        path = fr.x0 - torch.cumsum(v, 0) / K  # path[k] = guess of x_{k+1}
        nodes = list(range(p, K))
        v[p:] = fr.v(nodes, path[p - 1 : K - 1])
    return fr.x0 - v.sum(0) / K


def warp_schedule(v: str):
    """'warp:N:S[:bB][:gG]' or 'euler:N:gG' -> (the FlowSchedule the lane runs, initial-noise scale G)."""
    from pi05_vllm.sampler import euler as euler_schedule, warp

    kind, n, *rest = v.split(":")
    opts = {o[0]: float(o[1:]) for o in rest[1 if kind == "warp" else 0:]}
    if kind == "euler":
        return euler_schedule(int(n)), opts.get("g", 1.0)
    return warp(int(n), float(rest[0]), opts.get("b", 0.0)), opts.get("g", 1.0)


def run_schedule(fr: Frame, sched, gamma: float = 1.0) -> torch.Tensor:
    """x <- x + h_k (v_k + beta_k (v_k - v_{k-1})) over a FlowSchedule's steps, from gamma x noise."""
    x, prev = fr.x0 * gamma if gamma != 1.0 else fr.x0, None
    for t, h, b in zip(sched.times, sched.steps, sched.betas):
        v = fr.ref.velocity(fr.kv, fr.n, x, torch.full((len(x),), t))
        x = x + h * (v + b * (v - prev) if b and prev is not None else v)
        prev = v
    return x


# ------------------------------------------------------------------------------------------- fitted combinations
def first_nodes(zero_path: bool) -> list[int]:
    return list(range(K)) if zero_path else [0]


def first_path(fr: Frame, zero_path: bool) -> torch.Tensor:
    t = grid()
    return torch.stack([fr.x0 * t[k] for k in first_nodes(zero_path)])


def prior_weights(n_cols: int, cols: list[tuple[int, int]], k: int) -> np.ndarray:
    """Picard's weights for x_k - x_0 over the velocity columns (pass, node): the latest evaluation of each node i < k,
    or the latest pass's nearest earlier node where a node was never evaluated."""
    w = np.zeros(n_cols)
    for i in range(k):
        best = None
        for c, (p, node) in enumerate(cols):
            if node <= i and (best is None or (node, p) >= best[0]):
                best = ((node, p), c)
        w[best[1]] -= 1.0 / K
    return w


def combine(fr: Frame, vs: torch.Tensor, w: np.ndarray) -> torch.Tensor:
    """x_0 + sum_c w_c v_c with vs [C, S, 15, 32]; w [C] or [R, C] (R targets at once)."""
    return fr.x0 + torch.einsum("...c,cshd->...shd", torch.from_numpy(np.asarray(w, np.float32)), vs)


def run_fitted(fr: Frame, fit: dict) -> torch.Tensor:
    vs = fr.v(fit["nodes"][0], first_path(fr, fit["zero_path"]))
    for p in range(1, fit["passes"]):
        vs = torch.cat([vs, fr.v(fit["nodes"][p], combine(fr, vs, np.asarray(fit["paths"][p - 1])))])
    return combine(fr, vs, np.asarray(fit["final"]))


def fit_sampler(frames: list[Frame], trajs: list[torch.Tensor], passes: int, zero_path: bool, ridge: float,
                shift_weight: float = 0.0) -> dict:
    """Sequential least squares: the coefficients of each pass's trajectory guess, then of the output (optionally with
    a penalty on its mean error per action dimension, see :s<W>)."""
    ends = torch.stack([tr[K] for tr in trajs])[..., :DIMS]  # [F, S, 15, 8]
    sigma = ends.std(1).pow(2).mean((0, 1)).sqrt()  # within-frame sample std per dimension
    wt = (torch.ones(15) * 0.25)
    wt[:8] = 1.0  # executed actions
    scale = (wt[:, None] / sigma).double()
    nodes = [first_nodes(zero_path)]
    vs = [fr.v(nodes[0], first_path(fr, zero_path)) for fr in frames]
    cols = [(0, n) for n in nodes[0]]
    fit = {"passes": passes, "zero_path": zero_path, "nodes": nodes, "paths": []}

    def solve(k: int) -> tuple[np.ndarray, float]:
        C = len(cols)
        ata, atb, bb, n = torch.zeros(C, C).double(), torch.zeros(C).double(), 0.0, 0
        mean_a, mean_b = torch.zeros(C, DIMS).double(), torch.zeros(DIMS).double()
        for fr, tr, v in zip(frames, trajs, vs):
            a = (v[..., :DIMS].double() * scale).reshape(C, -1)
            b = ((tr[k] - fr.x0)[..., :DIMS].double() * scale).reshape(-1)
            ata += a @ a.T
            atb += a @ b
            bb += float(b @ b)
            n += b.numel()
            mean_a += (v[..., :8, :DIMS].double() / sigma.double()).mean((1, 2))  # [C, DIMS]
            mean_b += ((tr[k] - fr.x0)[..., :8, :DIMS].double() / sigma.double()).mean((0, 1))
        w0 = torch.from_numpy(prior_weights(C, cols, k))
        lam = ridge * ata.diagonal().mean()
        lhs, rhs = ata + lam * torch.eye(C).double(), atb + lam * w0
        if k == K and shift_weight:
            mean_a, mean_b = mean_a / len(frames), mean_b / len(frames)
            lhs = lhs + shift_weight * n * (mean_a @ mean_a.T)
            rhs = rhs + shift_weight * n * (mean_a @ mean_b)
        w = torch.linalg.solve(lhs, rhs)
        res = float(w @ ata @ w - 2 * w @ atb + bb) / bb
        if k == K:
            fit["fit_mean_shift"] = ((w @ mean_a - mean_b) / (len(frames) if not shift_weight else 1)).tolist()
        return w.numpy(), max(res, 0.0) ** 0.5

    for p in range(1, passes):
        nxt = list(range(1 if zero_path else p, K))
        sol = [solve(k) for k in nxt]
        fit["paths"].append([s[0].tolist() for s in sol])
        nodes.append(nxt)
        w = np.asarray(fit["paths"][-1])
        vs = [torch.cat([v, fr.v(nxt, combine(fr, v, w))]) for fr, v in zip(frames, vs)]
        cols += [(p, n) for n in nxt]
    w, res = solve(K)
    fit.update({"final": w.tolist(), "fit_rel_rms": res, "rows_per_pass": [15 * len(n) for n in nodes]})
    return fit


# ------------------------------------------------------------------------------------------- study
@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", default="euler:5;euler:3;euler:2;picard:2;picard:3;picard:4;fit:2;fit:3;fitz:1;fitz:2;fitz:3")
    p.add_argument("--name", default="study")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--fit-frames", type=int, default=48)
    p.add_argument("--fit-samples", type=int, default=6)
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--export", help="a *_fits.json of an earlier run: export its schedules and exit")
    args = p.parse_args()
    if args.export:
        from pi05_vllm.sampler import PARALLEL_FITS_FILE, export_parallel

        src = json.loads(pathlib.Path(args.export).read_text())
        fits = {v.replace("fitz:", "parz").replace("fit:", "par").replace(":", ""): f
                for v, f in src.items() if v.startswith("fit") and ":" in v}
        names = export_parallel(fits, {"source": args.export, **{k: src[k] for k in ("ridge", "fit_samples")},
                                       "num_fit_frames": len(src["fit_frames"])})
        print(f"{', '.join(names)} -> {PARALLEL_FITS_FILE}")
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (CPU only)")
    torch.set_num_threads(args.threads)
    from scripts.dist_gate import H, per_frame, seed_std

    variants = [v for v in args.variants.split(";") if v]
    out_dir = ROOT / "results/sampler_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = CpuRef(args.model)
    n_all = len(np.load(args.data)["source"])
    items, prepare, codec = lane_inputs(args.data, n_all, 0, args.model)
    by_ep: dict[int, list[int]] = {}
    for i, (*_, ep) in enumerate(items):
        by_ep.setdefault(ep, []).append(i)
    eps = list(by_ep.values())
    study = [e[0] for e in eps[: args.frames]]  # bench/token_study.py's frames
    fit_set = [e[j % len(e)] for j, e in enumerate(eps[args.frames + 24 : args.frames + 24 + args.fit_frames])]
    base_file = ROOT / f"results/token_study/base_{args.frames}x{args.samples}.npz"
    z = np.load(base_file)
    assert z["frames"].tolist() == study, "token_study baseline was computed on other frames"
    base = z["robot"]

    t0 = time.time()
    fits = {}
    wanted = sorted({v for v in variants if v.startswith("fit")})
    if wanted:
        frames, trajs = [], []
        for i in fit_set:
            x0 = np.random.default_rng((778, i)).standard_normal((args.fit_samples, 15, 32), dtype=np.float32)
            frames.append(Frame(ref, *prepare(items[i][0]), torch.from_numpy(x0)))
            trajs.append(euler(frames[-1], K, trajectory=True))
        print(f"fit set: {len(frames)} frames x {args.fit_samples} noises ({time.time() - t0:.0f} s)", flush=True)
        for v in wanted:
            kind, n, *opt = v.split(":")
            sw = float(opt[0][1:]) if opt else 0.0
            fits[v] = fit_sampler(frames, trajs, int(n), kind == "fitz", args.ridge, shift_weight=sw)
            print(f"{v}: fit rel rms {fits[v]['fit_rel_rms']:.4f}, rows per pass {fits[v]['rows_per_pass']}, fit-set "
                  f"mean shift {np.round(fits[v]['fit_mean_shift'], 3).tolist()} ({time.time() - t0:.0f} s)", flush=True)
        del frames, trajs
        (out_dir / f"{args.name}_fits.json").write_text(json.dumps(
            {"ridge": args.ridge, "fit_frames": fit_set, "fit_samples": args.fit_samples, **fits}, indent=1))

    cands = {v: [] for v in variants}
    for n, i in enumerate(study):
        x0 = np.random.default_rng((777, i)).standard_normal((args.samples, 15, 32), dtype=np.float32)
        fr = Frame(ref, *prepare(items[i][0]), torch.from_numpy(x0))
        for v in variants:
            kind, k = v.split(":")[:2]
            x = (run_schedule(fr, *warp_schedule(v)) if kind == "warp" or (kind == "euler" and v.count(":") > 1)
                 else euler(fr, int(k)) if kind == "euler" else picard(fr, int(k)) if kind == "picard"
                 else run_fitted(fr, fits[v]))
            cands[v].append(codec.actions(x.numpy()))
        if n % 8 == 7:
            print(f"frame {n + 1}/{len(study)} ({time.time() - t0:.0f} s)", flush=True)
    sigma = seed_std(base)
    res = {}
    print(f"{'variant':14s} passes  relL2(med/p90)  energy(mean/p95)  shift(max dim)  spread  gripper switch  shift by dim")
    for v in variants:
        c = np.stack(cands[v]).astype(np.float32)
        a, b = c[:, :, :H], base[:, :, :H]
        rel = np.sqrt(((a - b) ** 2).sum((1, 2, 3)) / (b**2).sum((1, 2, 3)))
        pf = per_frame(base, c, sigma, paired=True)
        r = {"passes": int(v.split(":")[1]), "shift_by_dim": np.round(pf["shift"].mean(0), 4).tolist(), "rel_l2_median": float(np.median(rel)), "rel_l2_p90": float(np.quantile(rel, 0.9)),
             "energy_mean": float(pf["energy"].mean()), "energy_p95": float(np.quantile(pf["energy"], 0.95)),
             "shift_max": float(np.abs(pf["shift"].mean(0)).max()),
             "spread_ratio": float(pf["spread_c"].sum() / pf["spread_r"].sum()),
             "grip_switch_points": float(pf["grip_switch"].mean()), "frames": len(study), "samples": args.samples}
        res[v] = r
        print(f"{v:14s} {r['passes']:4d}    {r['rel_l2_median']:.4f}/{r['rel_l2_p90']:.4f}   {r['energy_mean']:.4f}/{r['energy_p95']:.4f}"
              f"     {r['shift_max']:.3f}        {r['spread_ratio']:.3f}   {r['grip_switch_points']:+.2f}   "
              f"{np.round(r['shift_by_dim'], 3).tolist()}", flush=True)
    path = out_dir / f"{args.name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **res}, indent=1))
    print(f"-> {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
