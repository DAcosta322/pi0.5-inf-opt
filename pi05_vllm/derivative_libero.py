"""The derivative policy's design in LIBERO's closed loop, with pi05_libero's own exact derivative (2026-12-19, fix 6 of the plan of that day).

  scripts/serve_openpi_ws.py --engine libero-derivative --model checkpoints/pi05_libero_vllm --max-size <limit>
  (client: bench/libero/libero_eval.py --send-prev; job: bench/libero_deriv_job.sh)

At every replan the client sends the newest observation f1 and the one a step before, f0. As i7 on DROID, but with the original model's own
derivative (pi05_train/derivative.py: fp32, J's product by central differences, SigLIP cut at layer 14) in place of the small model's:

  x = X(f0) + J (h(f1) - h(f0))           X: the original's 10 steps on f0, from the request's noise; h: SigLIP's state before layer `cut`

LIBERO's prompt has no state tokens (discrete_state_input=False), so the state terms of the DROID design are absent. The strict fallback is
C4L, LIBERO's gated lane, on f1 with the same noise, when the images changed (pi05_vllm/change.py, > max_change, decided first) or the
correction is too large (its norm over the first `replan` actions and the 7 robot dims, normalized units, > max_size). In LIBERO the
simulator waits for the policy, so preparing on f0 a step earlier would change only the timing: here both run at the replan.
Not i7 (whose J comes from a small model and is worse than the exact one), and LIBERO's frames are rendered, not camera frames.
"""

from __future__ import annotations

import time

import numpy as np

C4L = "schedule=warp4s070,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03"  # LIBERO's gated lane (bench/libero_pilot_job.sh)
PREV = {"observation/image": "prev/observation/image", "observation/wrist_image": "prev/observation/wrist_image",
        "observation/state": "prev/observation/state"}


class LiberoDerivativePolicy:
    def __init__(self, model_dir: str, *, fallback_levers: str = C4L, max_change: float = 0.05, max_size: float = float("inf"),
                 cut: int = 14, step: float = 0.1, replan: int = 5, memory: float = 0.25, flags: dict | None = None):
        import torch

        from pi05_train.derivative import Derivative
        from pi05_vllm import change
        from pi05_vllm.engine import make_llm
        from pi05_vllm.fastpath import TEXT_BUCKET_STEP, FastDroidPolicy, Pi05FastPath
        from pi05_vllm.io_processor import Pi05DroidCodec

        llm = make_llm(str(model_dir), gpu_memory_utilization=memory)
        cfg = llm.llm_engine.model_config.hf_config
        if getattr(cfg, "observation_format", "droid") != "libero" or getattr(cfg, "discrete_state_input", True):
            raise ValueError(f"{model_dir}: a LIBERO checkpoint without state tokens is expected")
        self.fast = Pi05FastPath.from_llm(llm, lossy=fallback_levers)
        self.fast.capture(list(range(TEXT_BUCKET_STEP, self.fast.max_text + 1, TEXT_BUCKET_STEP)))
        self.codec = Pi05DroidCodec(str(model_dir), cfg)
        self.policy = FastDroidPolicy(self.fast, self.codec)
        self.d = Derivative(model_dir, cut=cut, device="cuda", step=step)
        self.torch, self.change = torch, change
        change.warm()
        self.max_change, self.max_size, self.replan = float(max_change), float(max_size), int(replan)
        self.robot_dim = int(cfg.robot_action_dim)
        self.metadata = {"server": "pi05_vllm", "engine": "libero-derivative", "model": str(model_dir), "action_horizon": self.fast.horizon,
                         "action_dim": self.robot_dim, "fallback": self.fast.lossy.label(), "max_change": self.max_change,
                         "max_size": self.max_size, "cut": cut, "step": step, "replan": self.replan, "kernel_flags": flags or {}}

    def noise(self, obs: dict) -> np.ndarray:
        """The request's noise exactly as the fast lane draws it (Pi05FastPath.infer): given, or from "seed" on the host."""
        if obs.get("noise") is not None:
            return np.asarray(obs["noise"], np.float32)
        rng = np.random.default_rng(int(obs["seed"])) if obs.get("seed") is not None else np.random.default_rng()
        return rng.standard_normal((self.fast.horizon, self.fast.action_dim), dtype=np.float32)

    def derivative(self, new: list, old: list, ids: list[int], noise: np.ndarray) -> tuple[np.ndarray, float]:
        """(X(f0) + J (h(f1) - h(f0)) normalized [H, action_dim], the correction's size)."""
        torch, d = self.torch, self.d
        with torch.no_grad():
            imgs = torch.from_numpy(np.stack([np.stack(old), np.stack(new)])).to(d.m.device)
            h = d.hidden(imgs)
            eps = torch.from_numpy(noise).to(d.m.device)[None, None]
            base, [(lin, _, _)] = d.parts((h[0], None), [(h[0], None)], h[1] - h[0], np.zeros(8, np.int64), lambda vals: list(ids), eps)
        base, lin = base[0].double().cpu().numpy(), lin[0].double().cpu().numpy()  # [H, 8]
        size = float(np.sqrt((lin[: self.replan, : self.robot_dim] ** 2).sum()))
        x = np.zeros((self.fast.horizon, self.fast.action_dim), np.float32)
        x[:, :8] = base + lin
        return x, size

    def infer(self, obs: dict) -> dict:
        t0 = time.perf_counter()
        if any(k not in obs for k in PREV.values()):
            raise ValueError("libero-derivative needs the step before's observation (bench/libero/libero_eval.py --send-prev)")
        new, ids = self.policy.prepare(obs)
        old, ids_old = self.policy.prepare({**obs, **{k: obs[v] for k, v in PREV.items()}})
        if list(ids) != list(ids_old):
            raise ValueError("the two frames' prompts differ: LIBERO's prompt should hold no state")
        noise = self.noise(obs)
        moved = self.change.change(self.change.sharpness(new), self.change.sharpness(old))
        why, size = ("change" if moved > self.max_change else ""), float("nan")
        if not why:
            x, size = self.derivative(new, old, ids, noise)
            why = "size" if size > self.max_size else ""
        if why:
            x = self.fast.infer(new, ids, noise=noise)
        actions = np.asarray(self.codec.actions(x, None), np.float64)
        return {"actions": actions, "why": why, "size": size, "change": float(moved),
                "policy_timing": {"infer_ms": (time.perf_counter() - t0) * 1e3}}
