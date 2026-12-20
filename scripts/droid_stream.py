#!/usr/bin/env python
"""Whole DROID-100 episodes, every 15 Hz frame in order, for the frame-clock harness (bench/derivative_clock.py), 2026-12-19.
Timing only: DROID-100 is a sample of DROID 1.0 and may overlap training episodes, so nothing about quality is read from it.
  .venv/bin/python scripts/droid_stream.py --episodes 6 --out data/droid100_stream.npz
Arrays: ext_jpeg / wrist_jpeg (the shards' own JPEG bytes, concatenated) with ext_off / wrist_off [N + 1], joint [N, 7], gripper [N, 1],
episode [N] (0, 1, ...), step [N] (the frame's index in its episode), prompt [episodes], source [episodes] ("shard#episode/n").
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_droid_frames import INSTRUCTION_KEYS, PREFIX, parse_example, tfrecords  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default=str(ROOT / "data/droid_100_raw"))
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--min-frames", type=int, default=200)
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--out", default=str(ROOT / "data/droid100_stream.npz"))
    args = p.parse_args()
    blobs = {"ext": [], "wrist": []}
    joint, grip, episode, step, prompts, sources = [], [], [], [], [], []
    for path in sorted(pathlib.Path(args.raw).glob("*.tfrecord-*")):  # one episode per shard: different scenes
        for ep, record in enumerate(tfrecords(path)):
            ex = parse_example(record)
            n = len(ex.get(PREFIX + "exterior_image_1_left", []))
            instr = next((s for s in ([x.decode("utf-8", "replace").strip() for x in ex.get(k, [])] for k in INSTRUCTION_KEYS)
                          if s and s[0]), None)
            if instr is None or not args.min_frames <= n <= args.max_frames:
                continue
            e = len(prompts)
            for key, name in (("ext", "exterior_image_1_left"), ("wrist", "wrist_image_left")):
                blobs[key] += list(ex[PREFIX + name])
            joint.append(np.asarray(ex[PREFIX + "joint_position"], np.float64).reshape(n, 7))
            grip.append(np.asarray(ex[PREFIX + "gripper_position"], np.float64).reshape(n, 1))
            episode += [e] * n
            step += list(range(n))
            prompts.append(instr[0])
            sources.append(f"{path.name}#{ep}/{n}")
            print(f"episode {e}: {path.name}#{ep}, {n} frames, {instr[0]!r}", flush=True)
            break
        if len(prompts) == args.episodes:
            break
    out = {}
    for key, frames in blobs.items():
        out[f"{key}_off"] = np.concatenate([[0], np.cumsum([len(b) for b in frames])]).astype(np.int64)
        out[f"{key}_jpeg"] = np.frombuffer(b"".join(frames), np.uint8)
    np.savez(args.out, joint=np.concatenate(joint), gripper=np.concatenate(grip), episode=np.asarray(episode), step=np.asarray(step),
             prompt=np.asarray(prompts), source=np.asarray(sources), **out)
    print(f"{len(episode)} frames from {len(prompts)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
