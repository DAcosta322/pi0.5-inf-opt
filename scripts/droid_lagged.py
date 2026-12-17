#!/usr/bin/env python
"""Frames with their predecessors, from the DROID-100 shards in data/droid_100_raw (2026-12-16; for the prepared track,
bench/stale_probe.py): per episode a few steps t, each with the frames LAGS steps (at 15 Hz) earlier.
  .venv/bin/python scripts/droid_lagged.py --per-episode 3 --out data/droid100_lagged.npz
Arrays: exterior, wrist [N, L, 180, 320, 3] uint8, joint_position [N, L, 7], gripper_position [N, L, 1], prompt [N],
source [N] ("shard#episode@t/n"), lags [L] (lags[0] = 0, the newest frame).
"""

from __future__ import annotations

import argparse
import io
import pathlib
import sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_droid_frames import INSTRUCTION_KEYS, PREFIX, parse_example, tfrecords  # noqa: E402

LAGS = (0, 1, 2, 4, 8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(ROOT / "data/droid_100_raw"))
    p.add_argument("--per-episode", type=int, default=3)
    p.add_argument("--out", default=str(ROOT / "data/droid100_lagged.npz"))
    args = p.parse_args()
    out = {k: [] for k in ("exterior", "wrist", "joint_position", "gripper_position", "prompt", "source")}
    for path in sorted(pathlib.Path(args.raw).glob("*.tfrecord-*")):
        for ep, record in enumerate(tfrecords(path)):
            ex = parse_example(record)
            n = len(ex.get(PREFIX + "exterior_image_1_left", []))
            instr = next((s for s in ([x.decode("utf-8", "replace").strip() for x in ex.get(k, [])]
                                      for k in INSTRUCTION_KEYS) if s and s[0]), None)
            if n < 4 * max(LAGS) or instr is None:
                continue
            joints = np.asarray(ex[PREFIX + "joint_position"], np.float64).reshape(n, 7)
            grip = np.asarray(ex[PREFIX + "gripper_position"], np.float64).reshape(n, 1)
            for k in range(args.per_episode):
                t = max(int((k + 1) * n / (args.per_episode + 1)), max(LAGS))
                for key, name in (("exterior", "exterior_image_1_left"), ("wrist", "wrist_image_left")):
                    out[key].append(np.stack([np.asarray(Image.open(io.BytesIO(ex[PREFIX + name][t - d])).convert("RGB"))
                                              for d in LAGS]))
                out["joint_position"].append(np.stack([joints[t - d] for d in LAGS]))
                out["gripper_position"].append(np.stack([grip[t - d] for d in LAGS]))
                out["prompt"].append(instr[0])
                out["source"].append(f"{path.name}#{ep}@{t}/{n}")
    np.savez_compressed(args.out, lags=np.asarray(LAGS), **{k: np.asarray(v) for k, v in out.items()})
    print(f"{len(out['prompt'])} frames from {len({s.split('@')[0] for s in out['source']})} episodes -> {args.out}")


if __name__ == "__main__":
    main()
