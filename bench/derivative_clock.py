#!/usr/bin/env python
"""The frame-clock harness (2026-12-19, fix 2A of the plan of that day): the derivative policy, or A17 alone, served as a robot would use it.

Frames of whole DROID-100 episodes (data/droid100_stream.npz, scripts/droid_stream.py; looped) arrive on a fixed clock (15 Hz): each is
captured at its nominal time and arrives after a random delay (|N(0, jitter)|); some are dropped (never sent, their number skipped); every
--burst-every-s seconds the next --burst-len calls are forced to fall back (as on an image change), to see whether one fallback makes the
next one. They go through pi05_vllm/derivative_serve.DerivativeService, the server's own worker, and latency is measured from the frame's
arrival to its answer, waits behind a prepare included. Recorded: every answer (why, wait, call), every prepare (time, captures) and skipped
prepare (why), overruns (a prepare still running when the next frame arrived), the GPU worker's busy share, and the GPU's SM clock,
temperature, power and throttle reasons every second (NVML).

  python bench/derivative_clock.py --rules new --every 1 --minutes 45 --out results/clock/new_every1.json      the opt-in, a call every frame
  python bench/derivative_clock.py --rules new --every 8 --minutes 15 ...                                     openpi DROID's schedule
  python bench/derivative_clock.py --rules old --every 1 --minutes 15 ...                                     as before 2026-12-19
  python bench/derivative_clock.py --rules a17 --every 1 --minutes 15 ...                                     the production default
  python bench/derivative_clock.py --sanity --out results/clock/sanity.json      the old benchmark's mode first (prepare untimed, then call)

Timing only: DROID-100 may overlap training episodes; nothing about the actions' quality is read from this.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import pathlib
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_vllm.derivative_rules import MAX_SCENE, SCENE_STAT  # noqa: E402


def load_stream(path: str) -> dict:
    from PIL import Image

    from pi05_vllm.openpi_compat import resize_with_pad

    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["episode"])
    images = np.empty((n, 2, 224, 224, 3), np.uint8)
    for i in range(n):
        for c, key in enumerate(("ext", "wrist")):
            blob = d[f"{key}_jpeg"][d[f"{key}_off"][i]: d[f"{key}_off"][i + 1]].tobytes()
            images[i, c] = resize_with_pad(np.asarray(Image.open(io.BytesIO(blob)).convert("RGB")))
    state = np.concatenate([d["joint"], d["gripper"]], axis=1)
    return {"images": images, "state": state, "prompt": [str(d["prompt"][e]) for e in d["episode"]], "episode": d["episode"], "n": n}


class Nvml:
    """One sample a second: SM clock (MHz), temperature (C), power (W), utilisation (%), throttle reasons (bit mask)."""

    def __init__(self, every: float = 1.0):
        self.samples, self.every, self.stop = [], every, threading.Event()
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
            self.name = pynvml.nvmlDeviceGetName(self.h)
        except Exception as e:  # noqa: BLE001
            self.nv, self.name = None, f"no NVML: {e}"
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        nv, h = self.nv, getattr(self, "h", None)
        while not self.stop.wait(self.every):
            if nv is None:
                return
            try:
                self.samples.append({"t": time.perf_counter(), "sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                                     "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                                     "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1e3, "util": nv.nvmlDeviceGetUtilizationRates(h).gpu,
                                     "throttle": int(nv.nvmlDeviceGetCurrentClocksEventReasons(h))})
            except Exception:  # noqa: BLE001
                pass

    def summary(self) -> dict:
        s = self.samples
        if not s:
            return {"device": self.name, "samples": 0}
        col = lambda k: np.asarray([x[k] for x in s], np.float64)  # noqa: E731
        idle_mask = 0x1  # NVML's "GPU idle" reason: not a slowdown
        return {"device": self.name, "samples": len(s), "sm_mhz_min": col("sm_mhz").min(), "sm_mhz_p50": float(np.median(col("sm_mhz"))),
                "temp_c_max": col("temp_c").max(), "temp_c_p50": float(np.median(col("temp_c"))), "power_w_mean": col("power_w").mean(),
                "power_w_max": col("power_w").max(), "util_mean": col("util").mean(),
                "throttled_share": float(np.mean([(x["throttle"] & ~idle_mask) != 0 for x in s])),
                # which reasons, as NVML's bit masks (hex) and how many samples had each: e.g. an application-clocks setting is not a slowdown
                "throttle_masks": {f"{m:#x}": c for m, c in sorted(collections.Counter(x["throttle"] for x in s).items())},
                "per_minute": [{k: float(np.median([x[k] for x in s[i: i + 60]])) for k in ("sm_mhz", "temp_c", "power_w")}
                               for i in range(0, len(s), 60)]}


def pct(x, qs=(50, 90, 99, 99.9)) -> dict:
    x = np.asarray(x, np.float64)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), **{f"p{q:g}": round(float(np.percentile(x, q)), 4) for q in qs}, "max": round(float(x.max()), 4),
            "mean": round(float(x.mean()), 4)}


def frames_of(s: dict, idx: list[int], t0: float = 0.0):
    from pi05_vllm.derivative_serve import Frame

    return [Frame(k, t0 + k / 15, 0.0, False, True, s["prompt"][i], s["state"][i], s["images"][i]) for k, i in enumerate(idx)]


def sanity(service, s: dict, iters: int) -> dict:
    """bench/derivative_lane_bench.py's latency mode on consecutive stream frames, on the worker thread: prepare (untimed) on frame i - 1,
    then call() on frame i (timed); then call_or_full() in the 2026-12-19 order with no fallback (limits off), and an image-change fallback
    decided before the call. dl_i7 measured call() at 1.47 ms p50 on the RTX PRO 6000."""
    from pi05_vllm.openpi_compat import predict_state

    e, out, done = service.e, {}, threading.Event()

    def job():
        try:
            lane, calls, full, early, preps = e.lane, [], [], [], []
            inf = float("inf")
            for k in range(iters + 20):
                i = 1 + (k * 7) % (s["n"] - 2)
                if s["episode"][i] != s["episode"][i - 1] or s["episode"][i - 1] != s["episode"][i - 2]:
                    continue
                prompt, st0, st1, stm = s["prompt"][i], s["state"][i], s["state"][i - 1], s["state"][i - 2]
                pred = predict_state(st1, stm)
                noise = e.noise(None)
                a = time.perf_counter()
                lane.prepare(s["images"][i - 1], e.ids(prompt, pred), e.norm(st1), e.norm(pred), noise, seq=0, t_capture=0.0, key=prompt)
                preps.append((time.perf_counter() - a) * 1e3)
                a = time.perf_counter()
                lane.call(s["images"][i], e.norm(st0))
                calls.append((time.perf_counter() - a) * 1e3)
                ids_new = e.strict_ids(prompt, st0)
                a = time.perf_counter()
                lane.call_or_full(s["images"][i], e.norm(st0), ids_new, noise, e.strict, inf, inf, seq=1, t_capture=1 / 15, key=prompt)
                full.append((time.perf_counter() - a) * 1e3)
                a = time.perf_counter()
                why = lane.call_or_full(s["images"][i], e.norm(st0), ids_new, noise, e.strict, -1.0, inf, seq=1, t_capture=1 / 15, key=prompt)[1]
                early.append((time.perf_counter() - a) * 1e3)
                assert why == "change", why
            # The image-change fallback: decided after the call since fix 4A was reverted (2026-12-19), so the call and A17 both run.
            out.update({"call": pct(calls[20:]), "call_or_full_no_fallback": pct(full[20:]), "change_fallback": pct(early[20:]),
                        "prepare": pct(preps[20:])})
        finally:
            done.set()

    from pi05_vllm.derivative_serve import Frame

    service.submit(Frame(-1, 0.0, time.perf_counter(), False, False, "", np.zeros(8), None, run=job))
    done.wait()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stream", default=str(ROOT / "data/droid100_stream.npz"))
    p.add_argument("--small", default=str(ROOT / "checkpoints/i7"))
    p.add_argument("--rules", choices=("new", "old", "a17"), default="new")
    p.add_argument("--every", type=int, default=1, help="a call every n-th frame (8: openpi DROID), a prepare on the frame before")
    p.add_argument("--minutes", type=float, default=45.0)
    p.add_argument("--hz", type=float, default=15.0)
    p.add_argument("--jitter-ms", type=float, default=2.0, help="arrival delay after capture: |N(0, this)|")
    p.add_argument("--drop", type=float, default=0.01, help="share of frames never sent")
    p.add_argument("--burst-every-s", type=float, default=30.0)
    p.add_argument("--burst-len", type=int, default=3)
    p.add_argument("--margin-ms", type=float, default=2.0)
    p.add_argument("--max-size", type=float, default=1.85)
    p.add_argument("--scene", default=SCENE_STAT)  # i7's scene fallback since 2026-12-19, 13:19 (runs before it: none, --max-scene inf)
    p.add_argument("--max-scene", type=float, default=MAX_SCENE)
    p.add_argument("--warmup-s", type=float, default=20.0, help="clock run first, not recorded")
    p.add_argument("--sanity", action="store_true", help="only the old benchmark's mode (and the 2026-12-19 call order)")
    p.add_argument("--sanity-iters", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    sys.setswitchinterval(2e-4)  # as the server: the GPU thread spins while it waits
    from pi05_vllm.derivative_serve import DerivativeEngine, DerivativeService, Frame

    t_load = time.time()
    s = load_stream(args.stream)
    print(f"stream: {s['n']} frames, {len(set(s['prompt']))} instructions, decoded in {time.time() - t_load:.0f} s", flush=True)
    engine = DerivativeEngine(None if args.rules == "a17" else args.small, max_size=args.max_size, scene=args.scene,
                              max_scene=args.max_scene)
    service = DerivativeService(engine, period=1.0 / args.hz, margin_s=args.margin_ms / 1e3, rules=args.rules)
    res = {"args": vars(args), "engine": engine.meta}
    if args.rules != "a17":
        warm = threading.Event()

        def warm_all():
            try:
                for q in dict.fromkeys(s["prompt"]):
                    engine.warm_prompt(q)
            finally:
                warm.set()

        service.submit(Frame(-1, 0.0, 0.0, False, False, "", np.zeros(8), None, run=warm_all))
        warm.wait()
        cal = service.calibrate(frames_of(s, list(range(1, 14))))
        res["calibration_prepare_ms"] = [round(1e3 * t, 2) for t in cal]
        print(f"prepare calibration: median {1e3 * float(np.median(cal)):.1f} ms over {len(cal)}", flush=True)
    if args.sanity:
        res["sanity"] = sanity(service, s, args.sanity_iters)
        print(json.dumps(res["sanity"], indent=1), flush=True)
        service.close()
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
        return

    rng = np.random.default_rng(args.seed)
    period = 1.0 / args.hz
    replies: dict[int, float] = {}
    lock = threading.Lock()

    def reply_of(seq):
        def got(r):
            with lock:
                replies[seq] = time.perf_counter()
                if "error" in r:
                    print("ERROR", r["error"], flush=True)
        return got

    def clock(seconds: float, k0: int, record: bool) -> tuple[list, int]:
        sent, k, t0 = [], k0, time.perf_counter() + 0.5
        burst_left, next_burst = 0, args.burst_every_s
        while True:
            t_cap = t0 + (k - k0) * period
            if t_cap - t0 > seconds:
                return sent, k
            i = k % s["n"]
            answer, prepare = (True, True) if args.every <= 1 else (k % args.every == 0, k % args.every == args.every - 1)
            arrive = t_cap + abs(rng.normal(0.0, args.jitter_ms / 1e3))
            drop = rng.random() < args.drop
            force = ""
            if record and answer and t_cap - t0 >= next_burst:
                burst_left, next_burst = args.burst_len, next_burst + args.burst_every_s
            if answer and burst_left > 0:
                force, burst_left = "change", burst_left - 1
            left = arrive - time.perf_counter()
            if left > 0:  # sleep, not spin: the GPU thread needs the GIL (latency counts from the actual hand-over below)
                time.sleep(left)
            if not drop:
                now = time.perf_counter()
                fr = Frame(k, t_cap, now, answer, prepare, s["prompt"][i], s["state"][i], s["images"][i], force=force,
                           reply=reply_of(k) if answer else None)
                service.submit(fr)
                sent.append({"seq": k, "t_capture": t_cap, "scheduled": arrive, "arrived": now, "answer": answer, "prepare": prepare,
                             "force": force})
            k += 1

    if args.warmup_s > 0:
        clock(args.warmup_s, 0, False)
        time.sleep(1.0)
    log0 = len(service.log)
    stats0 = dict(service.stats)
    nv = Nvml()
    nv.thread.start()
    t_start = time.perf_counter()
    sent, _ = clock(args.minutes * 60.0, 1_000_000, True)
    time.sleep(1.0)
    t_end = time.perf_counter()
    nv.stop.set()
    service.close()
    log = service.log[log0:]
    res["stats"] = {k: v - stats0.get(k, 0) for k, v in service.stats.items()}
    answers = [x for x in log if x["kind"] == "answer"]
    preps = [x for x in log if x["kind"] == "prep"]
    skips = [x for x in log if x["kind"] == "skip"]
    by_seq = {x["seq"]: x for x in sent}
    lat_sched = [1e3 * (replies[a["seq"]] - by_seq[a["seq"]]["scheduled"]) for a in answers if a["seq"] in replies and a["seq"] in by_seq]
    res["frames_sent"], res["seconds"] = len(sent), round(t_end - t_start, 1)
    res["answers"] = {"from_arrival_ms": pct([a["total_ms"] for a in answers]), "from_scheduled_arrival_ms": pct(lat_sched),
                      "wait_ms": pct([a["wait_ms"] for a in answers]), "waited_over_0.5ms": float(np.mean([a["wait_ms"] > 0.5 for a in answers])),
                      "by_why": {w or "derivative": {"share": round(float(np.mean([a["why"] == w for a in answers])), 4),
                                                     "total_ms": pct([a["total_ms"] for a in answers if a["why"] == w]),
                                                     # where a call's time goes (new rules): checks, call, scene, strict
                                                     "parts_ms": {p: pct([a["parts_ms"][p] for a in answers if a["why"] == w and p in a.get("parts_ms", {})])
                                                                  for p in sorted({p for a in answers if a["why"] == w for p in a.get("parts_ms", {})})}}
                                 for w in sorted({a["why"] for a in answers})},
                      "forced": int(sum(x["force"] == "change" for x in sent)), "unanswered": int(sum(x["answer"] for x in sent) - len(answers))}
    # a fallback that follows a fallback: is it caused by the one before (the next prepare skipped or late)?
    order = sorted(answers, key=lambda a: a["seq"])
    after = [b["why"] for a, b in zip(order, order[1:]) if a["why"] and b["seq"] == a["seq"] + 1]
    res["answers"]["after_a_fallback"] = {w or "derivative": after.count(w) for w in sorted(set(after))}
    arrivals = {x["seq"]: x["arrived"] for x in sent}
    over = [1e3 * (pr["end"] - arrivals[pr["seq"] + 1]) for pr in preps if pr["seq"] + 1 in arrivals]
    res["prepares"] = {"ms": pct([pr["ms"] for pr in preps if not pr["captured"]]), "captured": int(sum(pr["captured"] for pr in preps)),
                       "skipped": {w: int(sum(x["why"] == w for x in skips)) for w in sorted({x["why"] for x in skips})},
                       "forced": int(sum(bool(pr.get("forced")) for pr in preps)),  # after a deadline skip (derivative_rules.PrepClock)
                       "forced_overrun_ms": pct([1e3 * (pr["end"] - arrivals[pr["seq"] + 1]) for pr in preps
                                                 if pr.get("forced") and pr["seq"] + 1 in arrivals]),
                       "overrun_ms": pct([o for o in over if o > 0]), "overrun_share": float(np.mean([o > 0 for o in over])) if over else 0.0}
    busy = sum(a["end"] - a["start"] for a in answers) + sum(pr["end"] - pr["start"] for pr in preps)
    res["gpu_worker"] = {"busy_share": round(busy / (t_end - t_start), 4), "busy_ms_per_answer": round(1e3 * busy / max(1, len(answers)), 3)}
    res["nvml"] = nv.summary()
    print(json.dumps({k: res[k] for k in ("answers", "prepares", "gpu_worker", "stats")}, indent=1, default=float), flush=True)
    print(json.dumps({k: v for k, v in res["nvml"].items() if k != "per_minute"}, default=float), flush=True)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
