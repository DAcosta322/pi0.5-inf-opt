"""The difference policy in the serving engine (2026-12-17; pi05_train/train_diff.py trains it, REPORT.md "The difference policy").

  full, small = make_lanes(full_dir, full_levers, small_dir, small_levers)     # two engines in one process
  fast = DifferenceLane(full, small, time=0.7)
  fast.prepare(images, token_ids, noise)     # between calls, on every streamed frame; token_ids: the prompt with the state expected
                                             # at the next frame (openpi_compat.predict_state), noise: the next call's
  actions = fast.call(images, token_ids)     # on a call, with the next frame: [H - 1, action_dim], normalised
  actions, why = fast.call_or_full(images, token_ids, noise, strict)     # the same, or the strict lane's actions for this frame when
                                             # its images changed suddenly or the prepared frame is too old

Between calls the full model finishes its actions on the earlier frame, x_old (read one step late), and the small model S runs one pass on
the same frame. A call runs S alone, on the whole newest frame: x = x_old + S(newest) - S(earlier), S(f) = x_t - t v_S(x_t, t, f). The small
lane's schedule once<TTT> returns x_t - v, so t v = t (x_t - out) and x = [x_old - t out_old] + t out_new with the rows one step apart.
mean="input" (train_diff.py --mean input): S reads the mean of several finished action chunks, without noise, so its change holds for
the frame and not for one noise. prepare() then takes [group, H, action_dim] noises; the call's own is the first.

Only call() counts as latency, and the full model does not see the newest frame: say both wherever it is reported. With the fallback,
report how often it is taken and what those calls cost: a "change" call pays for the small model and the strict lane.
"""

from __future__ import annotations

import os
import time

import numpy as np

from pi05_vllm import change


def make_lanes(full_dir: str, full_levers: str, small_dir: str, small_levers: str, strict_levers: str | None = None, **engine):
    """The checkpoints' fast lanes: (full, small), and with strict_levers a third on full_dir for the fallback (its own engine, so its
    quantised weights need no swap). Every engine after the first gets its own K/V stash (PI05_STASH_KEY) and runs eager: vLLM caches
    compiled graphs across processes with the stash's key inside. The fast lane does not use vLLM's compiled graphs."""
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import Pi05FastPath

    if strict_levers is not None:
        engine = {"gpu_memory_utilization": 0.2, **engine}  # three engines on one GPU
    lanes = [Pi05FastPath.from_llm(make_llm(full_dir, **engine), lossy=full_levers)]
    more = [("pi05/small", small_dir, small_levers)] + ([] if strict_levers is None else [("pi05/strict", full_dir, strict_levers)])
    saved = os.environ.get("PI05_STASH_KEY")
    try:
        for key, where, levers in more:
            os.environ["PI05_STASH_KEY"] = key
            lanes.append(Pi05FastPath.from_llm(make_llm(where, **{**engine, "eager": True}), lossy=levers))
    finally:
        os.environ.pop("PI05_STASH_KEY", None) if saved is None else os.environ.update(PI05_STASH_KEY=saved)
    if len({x.stash_key for x in lanes}) != len(lanes):
        raise RuntimeError("two engines write the same K/V stash")
    return tuple(lanes)


class DifferenceLane:
    def __init__(self, full, small, time: float = 0.7, mean: str = ""):
        if mean not in ("", "input"):
            raise ValueError(f"mean={mean!r}: the lane runs one pass of the small model")
        self.mean = mean
        want = f"once{round(100 * time):03d}"
        if small.schedule != want or small.head is not None or small.lossy.noise_scale != 1.0:
            raise ValueError(f"the small lane needs schedule={want}, no head and noise=1, not {small.lossy}")
        self.full, self.small, self.t = full, small, float(time)
        self.prepared_at = float("-inf")
        self.x_t = self.base = self.rows = self.sharp_old = None
        self.moved = float("nan")

    def prepare(self, images_u8, token_ids, noise: np.ndarray) -> None:
        """noise [H, action_dim]: action j of the next call starts from noise[j]; with mean="input" [group, H, action_dim]."""
        e = np.roll(np.asarray(noise, np.float32), 1, axis=-2)  # row j + 1 of this frame is action j of the next
        if self.mean:
            x_all = self.full.infer_many(images_u8, token_ids, e)
            x_old, x_t = x_all[0], ((1.0 - self.t) * x_all.mean(0)).astype(np.float32)
        else:
            x_old = self.full.infer(images_u8, token_ids, noise=e)
            x_t = ((1.0 - self.t) * x_old + self.t * e).astype(np.float32)
        out = self.small.infer(images_u8, token_ids, noise=x_t)
        self.base = x_old[1:] - self.t * out[1:]
        self.x_t = np.roll(x_t, -1, axis=0)
        self.rows = [change.content_rows(x) for x in images_u8]
        self.sharp_old = change.sharpness(images_u8, self.rows)
        self.prepared_at = time.perf_counter()

    def call(self, images_u8, token_ids) -> np.ndarray:
        """[H - 1, action_dim] for the newest frame, its own state in the prompt."""
        return self._call(images_u8, token_ids)

    def _call(self, images_u8, token_ids, **kw) -> np.ndarray:
        if self.prepared_at == float("-inf"):
            raise RuntimeError("call() needs a prepare() on the frame before")
        return self.base + self.t * self.small.infer(images_u8, token_ids, noise=self.x_t, **kw)[:-1]

    def sample_many(self, old_u8, old_ids, images_u8, token_ids, noises: np.ndarray, group: int = 8) -> np.ndarray:
        """call()'s actions for S noises [S, H, action_dim] -> [S, H - 1, action_dim]: each lane runs its prefix once per frame
        (infer_many). With mean="input" every `group` noises in a row share one change, as the calls prepared with them would.
        Leaves nothing prepared."""
        self.prepared_at = float("-inf")
        e = np.roll(np.asarray(noises, np.float32), 1, axis=1)
        x_old = self.full.infer_many(old_u8, old_ids, e)
        x_t = ((1.0 - self.t) * x_old + self.t * e).astype(np.float32)
        if self.mean:
            x_t = ((1.0 - self.t) * x_old.reshape(-1, group, *x_old.shape[1:]).mean(1)).astype(np.float32)
        a = self.small.infer_many(old_u8, old_ids, x_t)[:, 1:]
        b = self.small.infer_many(images_u8, token_ids, np.roll(x_t, -1, axis=1))[:, :-1]
        d = self.t * (b - a)
        return x_old[:, 1:] + (np.repeat(d, group, axis=0) if self.mean else d)

    def call_or_full(self, images_u8, token_ids, noise: np.ndarray, strict, max_change: float = 0.08,
                     max_age: float = 0.1) -> tuple[np.ndarray, str]:
        """(actions, why): call()'s with why = "", or strict's (a full lane such as H2, all on the newest frame, [H, action_dim]) with
        why = "age" when the last prepare() is missing or more than max_age seconds old, or "change" when the images' sharpness changed
        by more than max_change (pi05_vllm/change.py). The check runs on the CPU while the GPU computes the small model, so a "change"
        call takes both models' time. self.moved keeps the last check's number."""
        if time.perf_counter() - self.prepared_at > max_age:
            return strict.infer(images_u8, token_ids, noise=noise), "age"

        def check() -> None:
            self.moved = change.change(change.sharpness(images_u8, self.rows), self.sharp_old)

        actions = self._call(images_u8, token_ids, during=check)
        if self.moved > max_change:
            return strict.infer(images_u8, token_ids, noise=noise), "change"
        return actions, ""
