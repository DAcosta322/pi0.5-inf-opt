"""When the derivative policy (pi05_vllm/derivative_lane.py) may answer, and when its prepare() may start: plain Python, tested on the CPU
(tests/test_cpu.py). 2026-12-19, fixes 2, 3, 5 and 8 of the plan of that day.

The policy was validated in one setting only: the call's frame comes exactly one frame (1/15 s) after the frame it was prepared on, and the
prepare finished before the call. Anything else goes to the strict lane (A17):
  stale()       frame identity, not wall-clock age: the client numbers its frames and stamps their capture times; a prep serves only the call
                on the next number, captured at most 1.5 periods after it (a dropped, repeated or reordered frame, or a camera that stalled,
                goes to the strict lane as "age"). The old rule (0.1 s since prepare() ended) let a derivative two frames old through.
  PrepClock     the deadline rule: a prepare starts only if, at its expected time plus a margin, it ends before the next frame is due; else
                it is skipped and the next call is an "age" fallback. The expected time is measured where it runs, so a slower GPU (or a 30 Hz
                camera) skips preps and serves the strict lane, the validated behaviour, instead of making calls wait. Changed on 2026-12-19
                (afternoon), after bench/serve_e2e.py's 15 Hz pass answered 600 of 600 calls on A17: prepares run seldom (a call every 8
                frames, or a slow client) take longer (56.7 against 53.7 ms p50 on the RTX PRO 6000, job clock), and once they had pushed the
                median up, the prepare after every fallback was skipped, so the next call fell back too, and no prepare ran to bring the
                median down. Now the expected time is the 10th percentile of the last 64 prepares, which a few prepares on a busy GPU bring
                down, and a deadline skip is never followed by a second one while a prepare started on its frame's arrival would fit: that
                prepare runs, and measures the GPU as it is now.
  scene_stat()  a statistic of the per-patch change of SigLIP's states between the two frames (|h(newest) - h(earlier)| / |h(earlier)|
                per patch), which the call graph computes anyway: candidates for a fallback on a change in what is in the scene, which the
                sharpness check (pi05_vllm/change.py) cannot see. Which statistic and limit, if any, is decided on dev by the rule written
                in results/REPORT.md before the data.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

PERIOD = 1.0 / 15.0  # DROID's control rate: the one setting the policy was validated in
MAX_GAP = 1.5  # periods between the two capture times, at most

SCENE_STATS = ("max", "top8", "mean")
# The scene fallback of i7 (2026-12-19, 13:19, job scene512): chosen on dev by the rule written at 08:57 and amended at 13:05 (results/REPORT.md),
# on 512-frame jump and paste arms. The fewest extra fallbacks on clean frames (0.29%) with every R1 row passing in all five arms and every
# shift bound <= 0.045: top8 above its 98th percentile on the clean dev frames.
SCENE_STAT, MAX_SCENE = "top8", 0.784670233156407


def stale(prep_seq: int | None, prep_t: float | None, seq: int | None, t: float | None, period: float = PERIOD,
          max_gap: float = MAX_GAP) -> bool:
    """True unless the prep was made on frame seq - 1 and frame seq was captured after it, at most max_gap periods later."""
    if prep_seq is None or seq is None or prep_t is None or t is None:
        return True
    if int(seq) != int(prep_seq) + 1:
        return True
    gap = float(t) - float(prep_t)
    return not (0.0 < gap <= max_gap * period) or not math.isfinite(gap)


def scene_stat(dh: np.ndarray, h: np.ndarray, stat: str = "max", cams: int = 2) -> float:
    """dh, h: per-patch norms [cams * patches] of h(newest) - h(earlier) and of h(earlier). The larger camera's statistic of their ratio:
    max (the patch that changed most), top8 (the mean of the 8 that changed most) or mean (over all patches, letterbox padding included)."""
    if stat not in SCENE_STATS:
        raise ValueError(f"scene statistic {stat!r}: one of {SCENE_STATS}")
    rel = (np.asarray(dh, np.float64) / np.maximum(np.asarray(h, np.float64), 1e-6)).reshape(cams, -1)
    if stat == "max":
        per = rel.max(axis=1)
    elif stat == "top8":
        per = -np.sort(-rel, axis=1)[:, :8].mean(axis=1)
    else:
        per = rel.mean(axis=1)
    return float(per.max())


class PrepClock:
    """The deadline rule. prep_s: the measured durations of the last `window` prepares (seed it with a calibration run); margin_s: how much
    earlier than the next frame a prepare must be expected to end, at its expected time (negative: an expected wait the next call may take).
    The expected time is the `quantile` of the window (0.1: see the module's docstring; the first version used the median). After a
    deadline skip the next prepare starts whenever one started on its frame's arrival would fit (expected time plus margin within a
    period): at worst its call waits the few ms it overruns, instead of a chain of fallbacks on old measurements. last: "fits", "forced"
    (that exception) or "skip", the last decision.

    With the RTX PRO 6000's prepares (53.7 ms p50 at a call every frame, job clock) and a 66.7 ms period a prepare may start up to about
    11 ms after its frame arrived at the default 2 ms margin; a fallback answer is sent 8.8 to 10.3 ms after its frame arrived (p50s of
    the "age", "change" and "size" fallbacks, job clock), so the prepare after one usually still starts. A slower GPU, whose prepare does not
    fit in a period at all, is never forced: every call goes to the strict lane.
    """

    def __init__(self, period: float = PERIOD, margin_s: float = 0.002, window: int = 64, seed: list[float] | None = None,
                 quantile: float = 0.1):
        self.period, self.margin, self.quantile = float(period), float(margin_s), float(quantile)
        self.times: deque[float] = deque(seed or [], maxlen=window)
        self.last = ""

    def record(self, seconds: float) -> None:
        self.times.append(float(seconds))

    @property
    def median(self) -> float:
        return float(np.median(self.times)) if self.times else float("inf")

    @property
    def expected(self) -> float:
        """The prepare time the rule assumes: the window's `quantile` (lower interpolation: one of the measured times)."""
        return float(np.quantile(self.times, self.quantile, method="lower")) if self.times else float("inf")

    def may_start(self, now: float, arrived: float) -> bool:
        """May a prepare on the frame that arrived at `arrived` start at `now` (both on the server's clock)? Sets `last`."""
        t = self.expected + self.margin
        if now + t <= arrived + self.period:
            self.last = "fits"
        elif self.last == "skip" and t <= self.period:
            self.last = "forced"
        else:
            self.last = "skip"
        return self.last != "skip"
