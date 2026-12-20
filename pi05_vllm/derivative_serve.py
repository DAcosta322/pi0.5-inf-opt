"""The derivative policy as a service (2026-12-19, fixes 1, 2 and 9 of the plan of that day). The production default is A17
(scripts/serve_openpi_ws.py --engine fast); this is the opt-in mode for one robot on its own GPU.

  engine = DerivativeEngine("checkpoints/i7")    # the original model (x_old), the small model's derivative lane, A17 (every fallback)
  service = DerivativeService(engine)            # one GPU worker thread; every GPU call of the process goes through it
  service.submit(frame)                          # from the websocket handler or the harness's clock; answers through frame.reply

The client streams its frames (pi05_vllm/stream_client.py), each with its number, its capture time and two flags: answer (a call on this
frame) and prepare (a call comes on the next one: on openpi's 8-step schedule only every 8th frame is prepared, about 11% of the GPU instead
of 86%). The worker answers every frame that asks, in order, then prepares the newest frame if it asks, no newer frame is waiting and the
deadline rule allows (derivative_rules.PrepClock); older pending preps are dropped. A call uses the prep only as derivative_rules.stale
allows (the frame right after the prep's, the same prompt); otherwise, and after the change, size or scene checks, A17 answers on the frame.
Answers: [8, 8] robot actions (the first 8 rows of the chunk: openpi DROID's open_loop_horizon) and why ("" or the fallback's reason).
A plain openpi request (no "stream" entry) gets A17's [15, 8] chunk.

rules="old" reproduces the policy as it was before 2026-12-19 (a prep on every frame that asks, valid for 0.1 s after it ended, the image
check during the call), for the harness's comparison; rules="a17" answers every call with A17 alone (the production default's timing
through the same worker; DerivativeEngine(None) loads A17 only).
"""

from __future__ import annotations

import collections
import dataclasses
import os
import pathlib
import queue
import threading
import time
import traceback
from typing import Callable

import numpy as np

from pi05_vllm.derivative_rules import MAX_SCENE, PERIOD, SCENE_STAT, PrepClock

ROOT = pathlib.Path(__file__).resolve().parents[1]
A17 = "weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"
ROWS = 8


@dataclasses.dataclass
class Frame:
    seq: int  # the client's frame number (consecutive at its camera rate)
    t_capture: float  # its capture time, client clock, seconds
    arrived: float  # time.perf_counter() when the server got it
    answer: bool
    prepare: bool
    prompt: str
    state: np.ndarray  # raw robot state [8]: 7 joint positions, gripper
    images: np.ndarray | None  # [2, 224, 224, 3] uint8 (exterior, wrist; resize_with_pad'ed), None on a state-only frame
    noise: np.ndarray | None = None  # [15, 32] float32: for a prep on this frame (its next call), or a fallback without a prep
    force: str = ""  # the harness's bursts: "change" makes this call fall back as on an image change
    plain: dict | None = None  # a plain openpi request: A17's whole chunk
    reply: Callable[[dict], None] | None = None
    run: Callable[[], None] | None = None  # work to do on the GPU thread instead (calibration)
    session_id: int = 0  # connection-scoped session id so reconnects never mix robot state history

    @property
    def streamed(self) -> bool:
        return self.plain is None and self.run is None


def frame_from_message(msg: dict, arrived: float) -> Frame:
    """A stream message: the openpi DROID observation (images may be left out when neither flag is set) plus
    "stream": {"seq", "t", "answer", "prepare"} and an optional "noise" [15, 32]."""
    from pi05_vllm.openpi_compat import DroidObservation, image_to_uint8

    st = msg["stream"]
    grip = np.asarray(msg["observation/gripper_position"], np.float64).reshape(-1)
    state = np.concatenate([np.asarray(msg["observation/joint_position"], np.float64).reshape(-1), grip])
    answer, prepare = bool(st.get("answer", True)), bool(st.get("prepare", False))
    images = None
    if answer or prepare:
        obs = DroidObservation.from_openpi_dict(msg)
        images = np.stack([image_to_uint8(im) for im in obs.images()])
    prompt = msg.get("prompt", "")
    noise = msg.get("noise")
    return Frame(int(st["seq"]), float(st["t"]), arrived, answer, prepare, prompt.decode() if isinstance(prompt, bytes) else str(prompt),
                 state, images, None if noise is None else np.asarray(noise, np.float32))


class DerivativeEngine:
    """The three lanes and the prompt and state conversions, as the R1 samples ran them (scripts/r1_sample_derivative_lane.py: the prompt
    with the predicted state for the prep, pi05_train.train_bridge.pair_item's normalised states)."""

    def __init__(self, small_dir: str | os.PathLike | None, *, full_model=ROOT / "checkpoints/pi05_droid_vllm",
                 full_levers: str = "weights=q1v,kernels=best,schedule=euler10", strict_model=ROOT / "checkpoints/a14_s2",
                 strict_levers: str = A17, ranks: int = 8, max_change: float = 0.05, max_size: float = 1.85, scene: str = SCENE_STAT,
                 max_scene: float = MAX_SCENE, memory: float = 0.2, seed: int = 0):
        from pi05_train.data import PromptIds
        from pi05_vllm.derivative_lane import DerivativeLane
        from pi05_vllm.engine import make_llm
        from pi05_vllm.fastpath import TEXT_BUCKET_STEP, FastDroidPolicy, Pi05FastPath
        from pi05_vllm.io_processor import Pi05DroidCodec

        self.full = self.lane = None
        if small_dir is not None:
            llm = make_llm(str(full_model), gpu_memory_utilization=memory)
            self.full = Pi05FastPath.from_llm(llm, lossy=full_levers)
            os.environ["PI05_STASH_KEY"] = "pi05/strict"  # as bench/derivative_lane_bench.py: two models in one process
        try:
            sllm = make_llm(str(strict_model), gpu_memory_utilization=memory, eager=small_dir is not None)
            self.strict = Pi05FastPath.from_llm(sllm, lossy=strict_levers)
        finally:
            os.environ.pop("PI05_STASH_KEY", None)
        for lane in (self.full, self.strict):  # no capture stall on a new prompt length
            if lane is not None:
                lane.capture(list(range(TEXT_BUCKET_STEP, lane.max_text + 1, TEXT_BUCKET_STEP)))
        self.strict_codec = Pi05DroidCodec(str(strict_model), sllm.llm_engine.model_config.hf_config)
        self.codec = self.strict_codec
        if small_dir is not None:
            self.lane = DerivativeLane(self.full, str(small_dir), ranks=ranks, cap=0.0)
            self.codec = Pi05DroidCodec(str(full_model), llm.llm_engine.model_config.hf_config)
        self.strict_policy = FastDroidPolicy(self.strict, self.strict_codec)
        self.ids = PromptIds(str(full_model))
        self.max_change, self.max_size, self.scene, self.max_scene = max_change, max_size, scene, max_scene
        self.rng = np.random.default_rng(seed)
        self.warmed: set[str] = set()
        self.meta = {"small": str(small_dir), "full_levers": self.full.lossy.label() if self.full else None, "strict_model": str(strict_model),
                     "strict_levers": self.strict.lossy.label(), "ranks": ranks, "max_change": max_change, "max_size": max_size,
                     "scene": scene, "max_scene": max_scene}

    def norm(self, raw_state: np.ndarray) -> np.ndarray:
        """pair_item's normalised state: the first 8 entries, clipped to [-2, 2]."""
        return np.clip(np.asarray(self.ids.stats["state"].normalize(np.asarray(raw_state, np.float64)), np.float32)[:8], -2, 2)

    def strict_ids(self, prompt: str, raw_state: np.ndarray) -> list[int]:
        st = self.strict_codec.norm_stats["state"].normalize(np.asarray(raw_state, np.float64))
        return self.strict_codec.tokenizer.prompt_ids(prompt, st)

    def noise(self, given: np.ndarray | None) -> np.ndarray:
        return given if given is not None else self.rng.standard_normal((self.strict.horizon, self.strict.action_dim), dtype=np.float32)

    def warm_prompt(self, prompt: str) -> int:
        """Capture the prep's graphs for every length this instruction's prompt can have (8 state values of 2 to 4 tokens), once per
        instruction: seconds, outside any timed prepare. Invalidates the current prep (warm() overwrites J). Returns the lengths captured."""
        if prompt in self.warmed:
            return 0
        tok = self.ids.tok
        base = len(tok.compose(prompt, []))  # the head and the tail
        sizes = [len(t) for t in tok.value_tokens.values() if t is not None]
        n = 0
        for length in range(base + 8 * min(sizes), base + 8 * max(sizes) + 1):
            if length not in self.lane.graphs:
                self.lane.warm(length)
                n += 1
        self.lane.invalidate()
        self.warmed.add(prompt)
        return n

    def robot(self, actions: np.ndarray, strict: bool) -> np.ndarray:
        """[8, 8] normalised -> [8, 8] robot actions (the scorer's unnormalisation: padded to the model's width)."""
        codec = self.strict_codec if strict else self.codec
        pad = np.zeros((len(actions), self.strict.action_dim), np.float32)
        pad[:, :8] = actions
        return np.asarray(codec.actions(pad), np.float64)[:, :8]


class DerivativeService:
    """One GPU worker thread (see the module's docstring). stats: counts by event; log: bounded ring buffer of events
    (disabled when max_log == 0 / keep_log=False so long-running servers never leak memory)."""

    def __init__(self, engine: DerivativeEngine, *, period: float = PERIOD, margin_s: float = 0.002, rules: str = "new",
                 prep_seed: list[float] | None = None, keep_log: bool = True, max_log: int | None = None,
                 drop_stale_answers: bool = True, inline_prompt_capture: bool = True):
        if rules not in ("new", "old", "a17"):
            raise ValueError(f"rules {rules!r}: new, old or a17")
        if rules != "a17" and engine.lane is None:
            raise ValueError("rules new / old need the derivative lane: DerivativeEngine(small_dir)")
        self.e, self.period, self.rules = engine, float(period), rules
        self.clock = PrepClock(period, margin_s, seed=prep_seed)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.states: collections.OrderedDict[int, np.ndarray] = collections.OrderedDict()
        self.active_session: int | None = None
        self.prep_noise: np.ndarray | None = None
        self.drop_stale_answers = bool(drop_stale_answers)
        self.inline_prompt_capture = bool(inline_prompt_capture)
        self.stats: collections.Counter = collections.Counter()
        if not keep_log or max_log == 0:
            self.log: collections.deque | list | None = None
        elif max_log is not None:
            self.log = collections.deque(maxlen=int(max_log))
        else:
            self.log = []
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="pi05-gpu", daemon=True)
        self.thread.start()

    def reset_session(self, session_id: int | None = None) -> None:
        """Queue a session boundary reset on the GPU thread so reconnecting clients never inherit stale robot states."""
        done = threading.Event()

        def _do():
            self.states.clear()
            self.prep_noise = None
            self.active_session = session_id
            if self.e.lane is not None:
                self.e.lane.invalidate()
            done.set()

        self.q.put(Frame(-1, 0.0, time.perf_counter(), False, False, "", np.zeros(8), None, run=_do))
        done.wait(timeout=10.0)

    def submit(self, frame: Frame | None) -> None:
        self.q.put(frame)

    def close(self) -> None:
        self.q.put(None)
        self.thread.join()

    # ------------------------------------------------------------------------------------------- the worker
    def _run(self) -> None:
        import torch

        dev = getattr(self.e.strict, "device", None)
        if dev is not None and str(dev).startswith("cuda"):  # a fake engine in the CPU tests has none
            torch.cuda.set_device(dev)
        while True:
            batch = [self.q.get()]
            while True:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            stop = any(f is None for f in batch)
            batch = [f for f in batch if f is not None]
            for fr in batch:
                if fr.streamed:
                    if self.active_session is not None and fr.session_id != self.active_session:
                        self.states.clear()
                        self.prep_noise = None
                        if self.e.lane is not None:
                            self.e.lane.invalidate()
                    self.active_session = fr.session_id
                    self.states[fr.seq] = fr.state
                    while len(self.states) > 16:
                        self.states.popitem(last=False)
            # Latest-frame-wins for queued streamed answers: avoid head-of-line blocking on obsolete frames after a stall.
            stream_answers = [i for i, f in enumerate(batch) if f.streamed and f.answer]
            latest_stream_answer = stream_answers[-1] if (self.drop_stale_answers and len(stream_answers) > 1) else None
            for idx_f, fr in enumerate(batch):
                try:
                    if fr.run is not None:
                        fr.run()
                    elif fr.plain is not None:
                        self._plain(fr)
                    elif fr.answer:
                        if latest_stream_answer is not None and idx_f != latest_stream_answer:
                            self.stats["answer_dropped_stale"] += 1
                            if fr.reply is not None:
                                fr.reply({"dropped_stale": True, "seq": fr.seq, "why": "stale_queue"})
                            continue
                        self._answer(fr)
                except Exception as e:  # noqa: BLE001 - the client gets the error, the worker goes on
                    self.stats["errors"] += 1
                    self.error = e
                    if fr.reply is not None:
                        fr.reply({"error": traceback.format_exc()})
            # Inspect the newest streamed frame independently of plain requests drained in the same batch.
            streamed = [f for f in batch if f.streamed]
            asked = [f for f in streamed if f.prepare]
            if asked:
                latest_streamed = streamed[-1]
                self.stats["prep_dropped_older"] += len(asked) - (asked[-1] is latest_streamed)
                if latest_streamed.prepare:
                    try:
                        self._maybe_prepare(latest_streamed)
                    except Exception as e:  # noqa: BLE001
                        self.stats["errors"] += 1
                        self.error = e
                        self.e.lane.invalidate()
                        traceback.print_exc()
            if stop:
                return

    def _plain(self, fr: Frame) -> None:
        t0 = time.perf_counter()
        actions = np.asarray(self.e.strict_policy.infer(fr.plain), np.float64)
        t1 = time.perf_counter()
        self.stats["plain"] += 1
        fr.reply({"actions": actions, "policy_timing": {"infer_ms": (t1 - t0) * 1e3, "wait_ms": (t0 - fr.arrived) * 1e3}})

    def _answer(self, fr: Frame) -> None:
        e, lane = self.e, self.e.lane
        t0 = time.perf_counter()
        if fr.images is None:
            raise ValueError(f"frame {fr.seq}: a call needs the images")
        if self.rules == "a17":
            actions = e.strict.infer(fr.images, e.strict_ids(fr.prompt, fr.state), noise=e.noise(fr.noise))
            robot, t1 = e.robot(actions[:ROWS, :8], strict=True), time.perf_counter()
            self.stats["answer_a17"] += 1
            rec = {"seq": fr.seq, "why": "a17", "arrived": fr.arrived, "start": t0, "end": t1, "wait_ms": (t0 - fr.arrived) * 1e3,
                   "call_ms": (t1 - t0) * 1e3, "total_ms": (t1 - fr.arrived) * 1e3}
            if self.log is not None:
                self.log.append({"kind": "answer", **rec})
            if fr.reply is not None:
                fr.reply({"actions": robot, "why": "a17", "seq": fr.seq, "server_timing": {k: rec[k] for k in ("wait_ms", "call_ms", "total_ms")}})
            return
        ids_new, s_new = e.strict_ids(fr.prompt, fr.state), e.norm(fr.state)
        prepped = lane.prep_seq is not None and fr.seq == lane.prep_seq + 1
        # Never silently override caller-provided explicit noise with a different prepared noise.
        noise_mismatch = (fr.noise is not None and self.prep_noise is not None
                          and not np.array_equal(fr.noise, self.prep_noise))
        noise = (self.prep_noise if (prepped and self.prep_noise is not None and fr.noise is None)
                 else e.noise(fr.noise))
        max_change = -1.0 if fr.force == "change" else e.max_change
        if noise_mismatch:
            lane.moved = lane.size = lane.scene = float("nan")
            actions, why = e.strict.infer(fr.images, ids_new, noise=noise)[:ROWS, :8], "noise"
        elif self.rules == "new":
            actions, why = lane.call_or_full(fr.images, s_new, ids_new, noise, e.strict, max_change, e.max_size, seq=fr.seq,
                                             t_capture=fr.t_capture, key=fr.prompt, period=self.period, max_scene=e.max_scene,
                                             scene=e.scene)
        else:  # as before 2026-12-19
            lane.moved = lane.size = lane.scene = float("nan")
            why = "age" if time.perf_counter() - lane.prepared_at > 0.1 else ""
            if not why:
                actions = lane.call(fr.images, s_new, check=True)
                why = "change" if lane.moved > max_change else "size" if lane.size > e.max_size else ""
            if why:
                actions = e.strict.infer(fr.images, ids_new, noise=noise)[:ROWS, :8]
        robot = e.robot(actions, strict=bool(why))
        t1 = time.perf_counter()
        self.stats[f"answer_{why or 'derivative'}"] += 1
        rec = {"seq": fr.seq, "why": why, "arrived": fr.arrived, "start": t0, "end": t1, "wait_ms": (t0 - fr.arrived) * 1e3,
               "call_ms": (t1 - t0) * 1e3, "total_ms": (t1 - fr.arrived) * 1e3, "prep_seq": lane.prep_seq, "moved": lane.moved,
               "size": lane.size, "scene": lane.scene, "parts_ms": dict(getattr(lane, "timing", {})) if self.rules == "new" else {}}
        if self.log is not None:
            self.log.append({"kind": "answer", **rec})
        if fr.reply is not None:
            fr.reply({"actions": robot, "why": why, "seq": fr.seq, "server_timing": {k: rec[k] for k in ("wait_ms", "call_ms", "total_ms")}})

    def _maybe_prepare(self, fr: Frame) -> None:
        e, lane = self.e, self.e.lane
        now = time.perf_counter()
        if self.rules == "a17":
            return
        if not self.q.empty():
            why = "newer"  # a newer frame is waiting: this prep would serve nobody
        elif fr.images is None:
            why = "images"
        elif fr.seq - 1 not in self.states:
            why = "history"  # the state prediction needs the frame before (pair_item: predict_state(t - 1, t - 2))
        elif self.rules == "new" and not self.clock.may_start(now, fr.arrived):
            why = "deadline"
        else:
            why = ""
        forced = self.rules == "new" and self.clock.last == "forced"  # after a deadline skip (derivative_rules.PrepClock)
        if why:
            self.stats[f"prep_skipped_{why}"] += 1
            if self.log is not None:
                self.log.append({"kind": "skip", "seq": fr.seq, "why": why, "arrived": fr.arrived, "at": now})
            return
        from pi05_vllm.openpi_compat import predict_state

        pred = predict_state(fr.state, self.states[fr.seq - 1])
        prep_ids = e.ids(fr.prompt, pred)
        # Avoid multi-second 17-graph freeze on unseen prompts: if inline_prompt_capture=False, skip uncached lengths
        # so the robot gets an instant 8.8 ms A17 fallback; if True, capture only the single needed length (not 17).
        graphs = getattr(lane, "graphs", None)
        if not self.inline_prompt_capture and graphs is not None and len(prep_ids) not in graphs:
            self.stats["prep_skipped_warm"] += 1
            if self.log is not None:
                self.log.append({"kind": "skip", "seq": fr.seq, "why": "warm", "arrived": fr.arrived, "at": now})
            return
        captured = 0
        noise = e.noise(fr.noise)
        t0 = time.perf_counter()
        lane.prepare(fr.images, prep_ids, e.norm(fr.state), e.norm(pred), noise, seq=fr.seq, t_capture=fr.t_capture,
                     key=fr.prompt)
        t1 = time.perf_counter()
        captured += bool(lane.captured)
        if not captured:
            self.clock.record(t1 - t0)
        self.prep_noise = noise
        self.stats["prepared"] += 1
        self.stats["prep_forced"] += forced
        if self.log is not None:
            self.log.append({"kind": "prep", "seq": fr.seq, "arrived": fr.arrived, "start": t0, "end": t1, "ms": (t1 - t0) * 1e3,
                             "captured": bool(captured), "forced": forced})

    def calibrate(self, frames: list[Frame], n: int = 12) -> list[float]:
        """Prepare times on these frames (in order, consecutive), run in the worker before serving: the deadline rule's seed. Returns them."""
        done = threading.Event()
        out: list[float] = []

        def job():
            from pi05_vllm.openpi_compat import predict_state

            e = self.e
            try:
                for k in range(n):
                    fr, prev = frames[(k + 1) % len(frames)], frames[k % len(frames)]
                    e.warm_prompt(fr.prompt)
                    pred = predict_state(fr.state, prev.state)
                    t0 = time.perf_counter()
                    e.lane.prepare(fr.images, e.ids(fr.prompt, pred), e.norm(fr.state), e.norm(pred), e.noise(None))
                    if not e.lane.captured:
                        out.append(time.perf_counter() - t0)
                e.lane.invalidate()
                for t in out[2:]:
                    self.clock.record(t)
            finally:
                done.set()

        self.q.put(Frame(-1, 0.0, time.perf_counter(), False, False, "", np.zeros(8), None, run=job))
        done.wait()
        if self.error is not None and not out:
            raise RuntimeError("calibration failed") from self.error
        return out
