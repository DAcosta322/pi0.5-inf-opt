#!/usr/bin/env python
"""R2 episode driver: PolaRiS environments against our openpi-protocol policy server (scripts/serve_openpi_ws.py).

Runs in PolaRiS's own environment (Python 3.11, Isaac Lab 2.3), not the project venv:

  OMNI_KIT_ACCEPT_EULA=YES POLARIS_DATA_PATH=<PolaRiS-Hub> <polaris>/.venv/bin/python bench/polaris/polaris_eval.py \
      --environment DROID-FoodBussing --episodes 100 --port 8765 --seed-base 0 --out results/r2/<arm>/episodes.jsonl

One environment per process, as in PolaRiS's own eval.py (one Isaac stage per app); bench/polaris_job.sh starts
the server and loops this driver over the environments in one Slurm job. The control loop is PolaRiS's
scripts/eval.py with its DroidJointPos client: 224x224 resize_with_pad on the client, a new chunk every
`open_loop_horizon` (8) steps, gripper binarised at 0.5, splat rendering only for observations a request uses.
Differences, all for the paired design: every request carries a seed derived from (environment, episode, chunk), so
two arms with the same --seed-base see the same initial condition and the same policy noise; optional image
perturbations (pi05_vllm/perturb.py kinds) on the raw 1280x720 renders; one JSON line per episode with rubric success
and progress, latency and the server's metadata (engine, lossy label and digest). Episodes already in --out are
skipped, so a killed job resumes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENVIRONMENTS = ("DROID-BlockStackKitchen", "DROID-FoodBussing", "DROID-PanClean", "DROID-MoveLatteCup",
                "DROID-OrganizeTools", "DROID-TapeIntoContainer")


def load_perturb():
    """pi05_vllm/perturb.py by path (numpy + PIL only): importing the pi05_vllm package would need vLLM."""
    spec = importlib.util.spec_from_file_location("pi05_perturb", ROOT / "pi05_vllm" / "perturb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def request_seed(seed_base: int, environment: str, episode: int, chunk: int) -> int:
    return (seed_base * 1_000_003 + zlib.crc32(f"{environment}:{episode}:{chunk}".encode())) % (2**31 - 1)


def done_keys(path: pathlib.Path) -> set:
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["environment"], r["episode"], r["seed_base"], r.get("perturb")))
    return keys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--environment", default="DROID-FoodBussing", choices=ENVIRONMENTS)
    p.add_argument("--episodes", type=int, default=1, help="per environment (initial conditions cycle)")
    p.add_argument("--first-episode", type=int, default=0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open-loop-horizon", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=0, help="same value in both arms of a pair; differ for A/A")
    p.add_argument("--perturb", default=None, help="an image perturbation kind from pi05_vllm/perturb.py")
    p.add_argument("--max-steps", type=int, default=None, help="cap the episode length (smoke tests)")
    p.add_argument("--video-dir", default=None, help="save the policy's 224x224 views per episode (mp4)")
    p.add_argument("--out", required=True, help="episodes.jsonl (appended)")
    args, rest = p.parse_known_args()
    sys.argv = sys.argv[:1] + rest  # leave only Isaac/Kit flags for the AppLauncher

    perturb = load_perturb() if args.perturb else None
    if perturb is not None and args.perturb not in perturb.KINDS:
        p.error(f"--perturb must be one of {perturb.KINDS}")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)

    t_launch = time.perf_counter()
    from isaaclab.app import AppLauncher  # must come before anything that imports Isaac Lab modules

    launcher_args, _ = argparse.ArgumentParser().parse_known_args()
    launcher_args.enable_cameras = True
    launcher_args.headless = True
    simulation_app = AppLauncher(launcher_args).app

    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    from openpi_client import image_tools, websocket_client_policy

    import polaris.environments  # noqa: F401  (registers the DROID-* environments)
    from polaris.utils import load_eval_initial_conditions

    print(f"app launch {time.perf_counter() - t_launch:.1f} s", flush=True)
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    server = client.get_server_metadata()
    print("server:", server, flush=True)
    H = args.open_loop_horizon

    name = args.environment
    t_env = time.perf_counter()
    env_cfg = parse_env_cfg(name, device="cuda", num_envs=1, use_fabric=True)
    env = gym.make(name, cfg=env_cfg)
    instruction, poses = load_eval_initial_conditions(usd=env.usd_file)
    print(f"{name}: {len(poses)} initial conditions, '{instruction}', setup {time.perf_counter() - t_env:.1f} s",
          flush=True)
    for ep in range(args.first_episode, args.first_episode + args.episodes):
        if (name, ep, args.seed_base, args.perturb) in done:
            continue
        t0 = time.perf_counter()
        obs, info = env.reset(object_positions=poses[ep % len(poses)])
        t_reset = time.perf_counter() - t0
        horizon = env.max_episode_length if args.max_steps is None else min(args.max_steps, env.max_episode_length)
        chunk, k, n_chunks, steps = None, H, 0, 0
        rtt_ms, server_ms, step_s, render_s, video = [], [], [], [], []
        while True:
            if k >= H:
                ext = np.asarray(obs["splat"]["external_cam"])
                wrist = np.asarray(obs["splat"]["wrist_cam"])
                if perturb is not None:
                    ext = perturb.perturb_image(ext, args.perturb, np.random.default_rng(
                        request_seed(args.seed_base, name, ep, n_chunks) * 2))
                    wrist = perturb.perturb_image(wrist, args.perturb, np.random.default_rng(
                        request_seed(args.seed_base, name, ep, n_chunks) * 2 + 1))
                state = obs["policy"]
                req = {
                    "observation/exterior_image_1_left": image_tools.resize_with_pad(ext, 224, 224),
                    "observation/wrist_image_left": image_tools.resize_with_pad(wrist, 224, 224),
                    "observation/joint_position": state["arm_joint_pos"].clone().detach().cpu().numpy()[0],
                    "observation/gripper_position": state["gripper_pos"].clone().detach().cpu().numpy()[0],
                    "prompt": instruction,
                    "seed": request_seed(args.seed_base, name, ep, n_chunks),
                }
                if args.video_dir:
                    video.append(np.concatenate([req["observation/exterior_image_1_left"],
                                                 req["observation/wrist_image_left"]], axis=1))
                t = time.perf_counter()
                resp = client.infer(req)
                rtt_ms.append((time.perf_counter() - t) * 1e3)
                server_ms.append(float(resp.get("server_timing", {}).get("infer_ms", float("nan"))))
                chunk = np.asarray(resp["actions"], dtype=np.float64)
                k, n_chunks = 0, n_chunks + 1
            action = chunk[k].copy()
            action[-1] = 1.0 if action[-1] > 0.5 else 0.0  # DroidJointPosClient's gripper binarisation
            k += 1
            expensive = k >= H  # render only the observation the next request will use
            t = time.perf_counter()
            obs, rew, term, trunc, info = env.step(torch.tensor(action).reshape(1, -1), expensive=expensive)
            (render_s if expensive else step_s).append(time.perf_counter() - t)
            steps += 1
            if term[0] or trunc[0] or steps >= horizon:
                break
        rubric = info["rubric"]
        record = {
            "environment": name, "episode": ep, "pose": ep % len(poses), "seed_base": args.seed_base,
            "perturb": args.perturb, "instruction": instruction, "steps": steps, "chunks": n_chunks,
            "max_steps": horizon, "terminated": bool(term[0]), "truncated": bool(trunc[0]),
            "success": bool(float(rubric["success"])), "progress": float(rubric["progress"]),
            "wall_s": time.perf_counter() - t0, "reset_s": t_reset,
            "step_ms_mean": 1e3 * float(np.mean(step_s)) if step_s else None,
            "render_step_ms_mean": 1e3 * float(np.mean(render_s)) if render_s else None,
            "rtt_ms_p50": float(np.median(rtt_ms)), "rtt_ms_p90": float(np.percentile(rtt_ms, 90)),
            "server_ms_p50": float(np.nanmedian(server_ms)) if server_ms else None,
            "server": server, "open_loop_horizon": H,
        }
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{name} ep {ep}: success {record['success']} progress {record['progress']:.2f} steps {steps} "
              f"wall {record['wall_s']:.1f} s (step {record['step_ms_mean']} ms, render step "
              f"{record['render_step_ms_mean']} ms, rtt p50 {record['rtt_ms_p50']:.1f} ms)", flush=True)
        if args.video_dir and video:
            import mediapy

            vdir = pathlib.Path(args.video_dir)
            vdir.mkdir(parents=True, exist_ok=True)
            mediapy.write_video(vdir / f"{name}_ep{ep}_s{args.seed_base}.mp4", video, fps=15 / H)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
