#!/usr/bin/env python
"""Closed-loop gate R2 (LIBERO fallback): LIBERO episodes against our openpi-protocol policy server.

Runs in the LIBERO environment (envs/libero/.venv, Python 3.8; scripts/setup_envs.sh libero), not the project venv:

  MUJOCO_GL=egl LIBERO_CONFIG_PATH=envs/libero/config \
  PYTHONPATH=third_party/openpi/third_party/libero:third_party/openpi/packages/openpi-client/src \
  envs/libero/.venv/bin/python bench/libero/libero_eval.py --suites libero_spatial --trials 50 --port 8765 \
      --seed-base 0 --out results/r2_libero/<arm>

bench/libero_job.sh starts the server and several workers of this driver in one Slurm job. The control loop is
openpi's examples/libero/main.py: 256x256 renders rotated by 180 degrees, resize_with_pad to 224x224 on the client,
the state (eef position, axis-angle, gripper qpos), a new chunk every --replan-steps (5) actions, 10 no-op steps
while objects settle, the suite's step limit, LIBERO's fixed initial states (50 per task). Differences, all for the
paired design:
  * every request carries a seed derived from (seed base, suite, task, trial, chunk), so two arms with the same
    --seed-base see the same initial state and the same policy noise;
  * the environment is re-seeded (--env-seed, openpi's 7) before every trial instead of once per task, so a trial
    does not depend on which trials ran before it in the same process (sharding, resuming);
  * optional image perturbations (pi05_vllm/perturb.py kinds) on the raw 256x256 renders; --perturb takes a
    comma-separated list and runs every selected trial once per kind (clean frames are never recorded over);
  * one JSON line per episode; trials already in --out are skipped, so a killed job resumes;
  * an exception inside an episode is recorded ("error") and counted as a failure, as openpi does, but logged;
  * --record-every N: the observations sent at every Nth chunk of trials below --record-trials are saved per episode
    (<out>/frames/*.npz: 224x224 images as sent, state, prompt, chunk index, success) for calibration and open-loop
    screens on pi05_libero (scripts/libero_frames.py merges them); --record-jpeg Q stores the images as JPEG
    (quality Q) instead, for training sets (scripts/libero_train_shards.py packs them);
  * --random-init: each trial starts from a new random placement (the environment seeded per trial from the
    request-seed scheme, then reset) instead of LIBERO's fixed initial states, so training frames collected this way
    never come from the evaluation's initial states.
  * --send-prev (2026-12-19, the derivative policy's design on LIBERO): every request also carries the observation of the
    step before ("prev/observation/image", "prev/observation/wrist_image", "prev/observation/state", processed as the
    newest); the server's --engine libero-derivative prepares on it. Its replies carry "why", "size" and "change", kept
    per episode ("why_counts", "sizes", "changes"). Every episode also records the gripper's open/close switches.
Work is split into units of (suite, task, perturbation, block of --block trials); worker k of W runs units u with
u % W == k.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import pathlib
import time
import traceback
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
DUMMY_ACTION = [0.0] * 6 + [-1.0]
RESOLUTION = 256  # resolution of the training renders


def load_perturb():
    """pi05_vllm/perturb.py by path (numpy + PIL only): importing the pi05_vllm package would need vLLM."""
    spec = importlib.util.spec_from_file_location("pi05_perturb", ROOT / "pi05_vllm" / "perturb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def request_seed(seed_base: int, suite: str, task: int, trial: int, chunk: int) -> int:
    return (seed_base * 1_000_003 + zlib.crc32(f"{suite}:{task}:{trial}:{chunk}".encode())) % (2**31 - 1)


def jpeg_blob(images, quality: int) -> tuple[np.ndarray, np.ndarray]:
    """JPEG-encode uint8 HxWx3 images into one byte array and offsets [N + 1] (data/droid_train's layout)."""
    import io

    from PIL import Image

    parts = []
    for im in images:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(im, np.uint8)).save(buf, format="JPEG", quality=quality)
        parts.append(np.frombuffer(buf.getvalue(), np.uint8))
    off = np.zeros(len(parts) + 1, np.int64)
    off[1:] = np.cumsum([len(x) for x in parts])
    return (np.concatenate(parts) if parts else np.zeros(0, np.uint8)), off


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite transform_utils.quat2axisangle, as copied into openpi's main.py."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def done_keys(out_dir: pathlib.Path) -> set:
    keys = set()
    for path in sorted(out_dir.glob("episodes*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["suite"], r["task_id"], r["trial"], r["seed_base"], r.get("perturb")))
    return keys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
    p.add_argument("--tasks", default=None, help="comma-separated task ids (default: all tasks of each suite)")
    p.add_argument("--trials", type=int, default=50, help="per task (LIBERO has 50 initial states per task)")
    p.add_argument("--first-trial", type=int, default=0)
    p.add_argument("--block", type=int, default=10, help="trials per work unit")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--env-seed", type=int, default=7)
    p.add_argument("--seed-base", type=int, default=0, help="same value in both arms of a pair; differ for A/A")
    p.add_argument("--perturb", default=None,
                   help="image perturbation kinds from pi05_vllm/perturb.py, comma-separated (each runs every trial)")
    p.add_argument("--max-steps", type=int, default=None, help="cap the episode length (smoke tests)")
    p.add_argument("--video-dir", default=None, help="save the policy's 224x224 views per episode (mp4)")
    p.add_argument("--record-every", type=int, default=0, help="save every Nth request's observation (0: off)")
    p.add_argument("--record-trials", type=int, default=5, help="record only trials below this index")
    p.add_argument("--record-jpeg", type=int, default=0, help="store recorded images as JPEG of this quality (0: raw)")
    p.add_argument("--random-init", action="store_true",
                   help="start each trial from a random placement instead of LIBERO's fixed initial states")
    p.add_argument("--send-prev", action="store_true", help="send the step before's observation with every request")
    p.add_argument("--out", required=True, help="output directory (episodes.w<worker>.jsonl, appended)")
    args = p.parse_args()

    kinds = [k for k in (args.perturb or "").split(",") if k]
    if kinds and args.send_prev:
        p.error("--send-prev is for clean frames (the earlier frame would need the same perturbation)")
    perturb = load_perturb() if kinds else None
    if perturb is not None and any(k not in perturb.KINDS for k in kinds):
        p.error(f"--perturb takes kinds from {perturb.KINDS}, comma-separated")
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"episodes.w{args.worker}.jsonl"
    done = done_keys(out_dir)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    suites = [s for s in args.suites.split(",") if s]
    bench = benchmark.get_benchmark_dict()
    units = []
    for suite in suites:
        ts = bench[suite]()
        task_ids = range(ts.n_tasks) if args.tasks is None else [int(t) for t in args.tasks.split(",")]
        for task_id in task_ids:
            for kind in kinds or [None]:
                for b in range(args.first_trial, args.first_trial + args.trials, args.block):
                    units.append((suite, task_id, b, min(b + args.block, args.first_trial + args.trials), kind))
    mine = [u for i, u in enumerate(units) if i % args.workers == args.worker]

    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    server = client.get_server_metadata()
    print(f"worker {args.worker}/{args.workers}: {len(mine)} of {len(units)} units; server {server}", flush=True)

    for suite, task_id, t_begin, t_end, kind in mine:
        todo = [t for t in range(t_begin, t_end) if (suite, task_id, t, args.seed_base, kind) not in done]
        if not todo:
            continue
        ts = bench[suite]()
        task = ts.get_task(task_id)
        init_states = ts.get_task_init_states(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        t_env = time.perf_counter()
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=RESOLUTION, camera_widths=RESOLUTION)
        setup_s = time.perf_counter() - t_env
        prompt = str(task.language)
        limit = MAX_STEPS[suite] if args.max_steps is None else min(args.max_steps, MAX_STEPS[suite])
        for trial in todo:
            t0 = time.perf_counter()
            if args.random_init:  # a new placement per trial, reproducible from the trial's key
                env.seed(request_seed(args.seed_base + 7_777, suite, task_id, trial, 0))
                env.reset()  # LIBERO's ControlEnv.reset returns nothing: read the sampled state back
                obs = env.set_init_state(env.get_sim_state())
            else:
                env.seed(args.env_seed)
                env.reset()
                obs = env.set_init_state(init_states[trial % len(init_states)])
            plan = collections.deque()
            t, chunk_idx, success, error = 0, 0, False, None
            rtt_ms, server_ms, video, rec = [], [], [], []
            whys, sizes, changes, grip_last, grip_switches = collections.Counter(), [], [], None, 0
            prev_obs = obs
            recording = args.record_every > 0 and trial < args.record_trials and kind is None  # clean frames only
            try:
                while t < limit + args.num_steps_wait:
                    if t < args.num_steps_wait:
                        prev_obs = obs
                        obs, _, _, _ = env.step(DUMMY_ACTION)
                        t += 1
                        continue
                    if not plan:
                        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        seed = request_seed(args.seed_base, suite, task_id, trial, chunk_idx)
                        if kind is not None:
                            img = perturb.perturb_image(img, kind, np.random.default_rng(2 * seed))
                            wrist = perturb.perturb_image(wrist, kind, np.random.default_rng(2 * seed + 1))
                        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                        wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 224, 224))
                        req = {
                            "observation/image": img,
                            "observation/wrist_image": wrist,
                            "observation/state": np.concatenate(
                                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                 obs["robot0_gripper_qpos"])),
                            "prompt": prompt,
                            "seed": seed,
                        }
                        if args.send_prev:  # the step before, processed as the newest (clean frames only)
                            req["prev/observation/image"] = image_tools.convert_to_uint8(image_tools.resize_with_pad(
                                np.ascontiguousarray(prev_obs["agentview_image"][::-1, ::-1]), 224, 224))
                            req["prev/observation/wrist_image"] = image_tools.convert_to_uint8(image_tools.resize_with_pad(
                                np.ascontiguousarray(prev_obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                            req["prev/observation/state"] = np.concatenate(
                                (prev_obs["robot0_eef_pos"], quat2axisangle(prev_obs["robot0_eef_quat"]),
                                 prev_obs["robot0_gripper_qpos"]))
                        if args.video_dir:
                            video.append(np.concatenate([img, wrist], axis=1))
                        if recording and chunk_idx % args.record_every == 0:
                            rec.append((chunk_idx, img, wrist, req["observation/state"].astype(np.float32)))
                        tr = time.perf_counter()
                        resp = client.infer(req)
                        rtt_ms.append((time.perf_counter() - tr) * 1e3)
                        server_ms.append(float(resp.get("server_timing", {}).get("infer_ms", float("nan"))))
                        if "why" in resp:
                            whys[str(resp["why"]) or "derivative"] += 1
                            sizes.append(float(resp.get("size", float("nan"))))
                            changes.append(float(resp.get("change", float("nan"))))
                        chunk = np.asarray(resp["actions"], dtype=np.float64)
                        if len(chunk) < args.replan_steps:
                            raise ValueError(f"policy returned {len(chunk)} actions, need {args.replan_steps}")
                        plan.extend(chunk[: args.replan_steps])
                        chunk_idx += 1
                    action = plan.popleft()
                    grip = bool(action[6] > 0)  # LIBERO: -1 opens, +1 closes
                    grip_switches += int(grip_last is not None and grip != grip_last)
                    grip_last = grip
                    prev_obs = obs
                    obs, _, done_flag, _ = env.step(action.tolist())
                    if done_flag:
                        success = True
                        break
                    t += 1
            except Exception:  # openpi counts the episode as a failure; keep the traceback
                error = traceback.format_exc(limit=4)
                print(f"{suite} task {task_id} trial {trial}: {error}", flush=True)
            record = {
                "suite": suite, "task_id": task_id, "task": prompt, "trial": trial, "seed_base": args.seed_base,
                "perturb": kind, "success": success, "steps": t - args.num_steps_wait,
                "chunks": chunk_idx, "max_steps": limit, "error": error, "wall_s": time.perf_counter() - t0,
                "env_setup_s": setup_s, "env_seed": args.env_seed, "replan_steps": args.replan_steps,
                "rtt_ms_p50": float(np.median(rtt_ms)) if rtt_ms else None,
                "rtt_ms_p90": float(np.percentile(rtt_ms, 90)) if rtt_ms else None,
                "server_ms_p50": float(np.nanmedian(server_ms)) if server_ms else None,
                "server": server, "init": "random" if args.random_init else "fixed", "gripper_switches": grip_switches,
            }
            if whys:
                record.update({"why_counts": dict(whys), "sizes": sizes, "changes": changes})
            if rec:  # before the episode line: a resumed job skips recorded episodes
                fdir = out_dir / "frames"
                fdir.mkdir(exist_ok=True)
                name = f"{suite}_t{task_id}_trial{trial}_s{args.seed_base}"
                tmp = fdir / (name + ".tmp.npz")
                if args.record_jpeg:
                    imgs = {}
                    for key, col in (("image", 1), ("wrist", 2)):
                        blob, off = jpeg_blob([r[col] for r in rec], args.record_jpeg)
                        imgs[key + "_jpeg"], imgs[key + "_off"] = blob, off
                else:
                    imgs = {"image": np.stack([r[1] for r in rec]), "wrist": np.stack([r[2] for r in rec])}
                np.savez_compressed(str(tmp), chunk=np.asarray([r[0] for r in rec]), **imgs,
                                    state=np.stack([r[3] for r in rec]), prompt=prompt, suite=suite, task_id=task_id,
                                    trial=trial, seed_base=args.seed_base, success=success,
                                    steps=t - args.num_steps_wait, init="random" if args.random_init else "fixed")
                tmp.replace(fdir / (name + ".npz"))
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"{suite} task {task_id} trial {trial}: success {success} steps {record['steps']} "
                  f"wall {record['wall_s']:.1f} s rtt p50 {record['rtt_ms_p50']} ms", flush=True)
            if args.video_dir and video:
                import imageio

                vdir = pathlib.Path(args.video_dir)
                vdir.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(str(vdir / f"{suite}_t{task_id}_trial{trial}_s{args.seed_base}.mp4"),
                                 video, fps=10 / args.replan_steps)
        env.close()


if __name__ == "__main__":
    main()
