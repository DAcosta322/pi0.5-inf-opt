"""Flow-matching step grids for the action expert (a Phase 3 lever).

openpi integrates dx/dt = v(x, t) from t = 1 (noise) to t = 0 with N uniform Euler steps (pi05_droid: N = 10).
A FlowSchedule fixes, for step k = 0 .. K-1:
  times[k]  the timestep fed to the time MLP (an fp32 value);
  steps[k]  h_k, the update step (negative; the steps sum to -1);
  betas[k]  velocity extrapolation: x <- x + h_k * (v_k + beta_k * (v_k - v_{k-1})), with beta_0 = 0.

euler(N) reproduces openpi exactly: times = flow_timesteps(N) (fp32 accumulation), h_k = -1/N as a Python float (so
h_k * v rounds to bf16 like JAX's weak-typed product and the sum stays fp32), betas = 0. Non-uniform grids with
fitted betas come from scripts/calibrate_sampler.py (results/sampler_fits.json) and are loaded by name.

A ParallelSchedule spends each sequential expert pass on several nodes of openpi's 10-step grid at once. An expert pass
is bound by streaming its weights, so 8 timesteps x 15 rows cost little more than one, and refining the whole
trajectory two or three times gets closer to the 10-step output than two or three Euler steps do. Its coefficients
come from bench/sampler_study.py --export (results/parallel_fits.json), also loaded by name.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
from collections.abc import Sequence

import numpy as np

from pi05_vllm.flow import flow_timesteps

FITS_FILE = pathlib.Path(__file__).resolve().parents[1] / "results/sampler_fits.json"
PARALLEL_FITS_FILE = FITS_FILE.with_name("parallel_fits.json")
PARALLEL_GRID = 10  # nodes of the grid a ParallelSchedule indexes: openpi's 10 Euler steps


@dataclasses.dataclass(frozen=True)
class FlowSchedule:
    name: str
    times: tuple[float, ...]
    steps: tuple[float, ...]
    betas: tuple[float, ...]

    def __post_init__(self):
        k = len(self.times)
        if k == 0 or len(self.steps) != k or len(self.betas) != k:
            raise ValueError(f"schedule {self.name}: times/steps/betas lengths differ")
        if self.betas[0] != 0.0:
            raise ValueError(f"schedule {self.name}: beta_0 must be 0 (no previous velocity)")
        if abs(sum(self.steps) + 1.0) > 1e-5:
            raise ValueError(f"schedule {self.name}: steps sum to {sum(self.steps)}, not -1")
        if any(not 0.0 < t <= 1.0 for t in self.times) or list(self.times) != sorted(self.times, reverse=True):
            raise ValueError(f"schedule {self.name}: times must decrease within (0, 1]")

    @property
    def num_steps(self) -> int:
        return len(self.times)

    def digest(self) -> str:
        blob = json.dumps([self.times, self.steps, self.betas], sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def to_json(self) -> dict:
        return {"name": self.name, "times": list(self.times), "steps": list(self.steps), "betas": list(self.betas)}


@dataclasses.dataclass(frozen=True)
class ParallelSchedule:
    """Pass p evaluates v at all grid nodes nodes[p] (t = 1 - node / 10) in one expert pass. With V the velocities of
    all earlier passes, in evaluation order, every point is a fixed linear combination:
      pass 0:  x = t * x_0 (the trajectory to the all-zero normalized action; node 0 is x_0 itself)
      pass p:  x_j = x_0 + sum_c paths[p - 1][j][c] * V[c]  for node j of nodes[p]
      output:  x_0 + sum_c final[c] * V[c]"""

    name: str
    nodes: tuple[tuple[int, ...], ...]
    paths: tuple[tuple[tuple[float, ...], ...], ...]
    final: tuple[float, ...]

    def __post_init__(self):
        if not self.nodes or len(self.paths) != len(self.nodes) - 1:
            raise ValueError(f"schedule {self.name}: need one path matrix per pass after the first")
        seen = 0
        for p, ns in enumerate(self.nodes):
            if not ns or list(ns) != sorted(set(ns)) or not 0 <= ns[0] <= ns[-1] < PARALLEL_GRID:
                raise ValueError(f"schedule {self.name}: pass {p} needs distinct increasing grid nodes, got {ns}")
            if p and (len(self.paths[p - 1]) != len(ns) or any(len(r) != seen for r in self.paths[p - 1])):
                raise ValueError(f"schedule {self.name}: paths[{p - 1}] must be {len(ns)} x {seen}")
            seen += len(ns)
        if len(self.final) != seen:
            raise ValueError(f"schedule {self.name}: final needs {seen} weights, got {len(self.final)}")

    @property
    def times(self) -> tuple[float, ...]:
        """The timesteps the adaRMS table is built for: the whole grid, so a node is a table row."""
        return tuple(flow_timesteps(PARALLEL_GRID))

    @property
    def num_steps(self) -> int:
        """Sequential expert passes."""
        return len(self.nodes)

    @property
    def max_nodes(self) -> int:
        return max(len(n) for n in self.nodes)

    def digest(self) -> str:
        blob = json.dumps(["parallel", self.nodes, self.paths, self.final]).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def to_json(self) -> dict:
        return {"name": self.name, "nodes": self.nodes, "paths": self.paths, "final": self.final}

    @classmethod
    def from_json(cls, name: str, d: dict) -> "ParallelSchedule":
        return cls(name, tuple(tuple(int(i) for i in n) for n in d["nodes"]),
                   tuple(tuple(tuple(float(w) for w in r) for r in m) for m in d["paths"]),
                   tuple(float(w) for w in d["final"]))


Schedule = FlowSchedule | ParallelSchedule


def picard(passes: int) -> ParallelSchedule:
    """Plain Picard iteration on the 10-step grid, as a ParallelSchedule whose first pass starts at node 0 only. Ten
    passes reproduce the 10 Euler steps (up to rounding): a check of the multi-node pass, not a fast sampler."""
    h = -1.0 / PARALLEL_GRID
    nodes, cols, paths = [(0,)], [(0, 0)], []

    def weights(k: int) -> tuple[float, ...]:  # x_k - x_0 from the latest evaluation of each node i < k
        w = [0.0] * len(cols)
        for i in range(k):
            w[max((c for c, (_, n) in enumerate(cols) if n <= i), key=lambda c: (cols[c][1], cols[c][0]))] += h
        return tuple(w)

    for p in range(1, passes):
        ns = tuple(range(p, PARALLEL_GRID))
        paths.append(tuple(weights(k) for k in ns))
        nodes.append(ns)
        cols += [(p, n) for n in ns]
    return ParallelSchedule(f"picard{passes}", tuple(nodes), tuple(paths), weights(PARALLEL_GRID))


def euler(num_steps: int) -> FlowSchedule:
    """openpi's uniform Euler grid (exact for its own step count)."""
    times = flow_timesteps(num_steps)
    h = -1.0 / num_steps
    return FlowSchedule(f"euler{num_steps}", tuple(times), (h,) * num_steps, (0.0,) * num_steps)


def grid(times: Sequence[float], betas: Sequence[float] | None = None, name: str | None = None) -> FlowSchedule:
    """Non-uniform grid: 1 = t_0 > t_1 > ... > t_{K-1} > 0, h_k = t_{k+1} - t_k with t_K = 0."""
    t = [float(np.float32(x)) for x in times]
    if t[0] != 1.0:
        raise ValueError("a grid starts at t = 1 (pure noise)")
    nxt = t[1:] + [0.0]
    steps = tuple(b - a for a, b in zip(t, nxt))
    betas = tuple(float(b) for b in (betas if betas is not None else [0.0] * len(t)))
    label = name or "grid_" + "_".join(f"{x:.3f}" for x in t[1:])
    return FlowSchedule(label, tuple(t), steps, betas)


def warp(num_steps: int, shift: float, beta: float = 0.0) -> FlowSchedule:
    """openpi's uniform grid u_k = 1 - k/N warped by t = S u / (1 + (S - 1) u): S < 1 takes a larger first step and finer
    steps near the data end, which in a Gaussian model of the flow keeps more of the sample spread than uniform steps
    (bench/sampler_study.py warp:N:S). beta: velocity extrapolation from the second step on. Named
    warp<N>s<round(100 S)>[b<round(100 beta)>], which get_schedule() parses back."""
    u = 1.0 - np.arange(num_steps) / num_steps
    t = shift * u / (1.0 + (shift - 1.0) * u)
    name = f"warp{num_steps}s{round(shift * 100):03d}" + (f"b{round(beta * 100):03d}" if beta else "")
    return grid(t.tolist(), [0.0] + [beta] * (num_steps - 1), name=name)


def export_parallel(fits: dict[str, dict], meta: dict | None = None) -> list[str]:
    """Write fitted ParallelSchedules (name -> {nodes, paths, final}) to results/parallel_fits.json, where
    get_schedule() finds them. Names must not collide with the non-uniform step fits."""
    taken = set(json.loads(FITS_FILE.read_text())) if FITS_FILE.exists() else set()
    old = json.loads(PARALLEL_FITS_FILE.read_text()) if PARALLEL_FITS_FILE.exists() else {}
    for name, fit in fits.items():
        if name in taken or re.fullmatch(r"(euler|picard|fit)\d+", name):
            raise ValueError(f"{name!r} already names another kind of schedule")
        sched = ParallelSchedule.from_json(name, fit)  # validates
        old[name] = {**sched.to_json(), "digest": sched.digest(), **(meta or {}),
                     **{k: fit[k] for k in ("fit_rel_rms",) if k in fit}}
    PARALLEL_FITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PARALLEL_FITS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(old, indent=1))
    tmp.replace(PARALLEL_FITS_FILE)
    return sorted(fits)


def get_schedule(spec: str | Schedule) -> Schedule:
    """'euler<N>', 'picard<P>', 'warp<N>s<SSS>[b<BBB>]' (warp()), 'once<TTT>' (one pass at t = TTT / 100 that returns x - v; the
    difference policy's, pi05_vllm/difference.py), or the name of a fitted schedule in results/sampler_fits.json (non-uniform steps) or
    results/parallel_fits.json (parallel in time)."""
    if isinstance(spec, (FlowSchedule, ParallelSchedule)):
        return spec
    m = re.fullmatch(r"(euler|picard)(\d+)", spec)
    if m:
        return (euler if m.group(1) == "euler" else picard)(int(m.group(2)))
    m = re.fullmatch(r"warp(\d+)s(\d{3})(?:b(\d{3}))?", spec)
    if m:
        return warp(int(m.group(1)), int(m.group(2)) / 100, int(m.group(3) or 0) / 100)
    m = re.fullmatch(r"once(\d{3})", spec)
    if m:
        return FlowSchedule(spec, (int(m.group(1)) / 100,), (-1.0,), (0.0,))
    if PARALLEL_FITS_FILE.exists():
        fits = json.loads(PARALLEL_FITS_FILE.read_text())
        if spec in fits:
            return ParallelSchedule.from_json(spec, fits[spec])
    if FITS_FILE.exists():
        fits = json.loads(FITS_FILE.read_text())
        if spec in fits:
            f = fits[spec]
            return FlowSchedule(spec, tuple(f["times"]), tuple(f["steps"]), tuple(f["betas"]))
    raise KeyError(f"unknown flow schedule {spec!r} (euler<N>, picard<P>, or a name in {FITS_FILE} or "
                   f"{PARALLEL_FITS_FILE})")


def save_fit(schedule: FlowSchedule, meta: dict | None = None) -> None:
    fits = json.loads(FITS_FILE.read_text()) if FITS_FILE.exists() else {}
    fits[schedule.name] = {**schedule.to_json(), "digest": schedule.digest(), **(meta or {})}
    FITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FITS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(fits, indent=1))
    tmp.replace(FITS_FILE)
