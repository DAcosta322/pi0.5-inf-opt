#!/usr/bin/env python
"""Real DROID frames for the validation gates, from the public DROID RLDS releases (no TensorFlow needed).

  python3 -I scripts/fetch_droid_frames.py [--shards 6,9,19,29,0] [--per-episode 3]
  python3 -I scripts/fetch_droid_frames.py --dataset droid_101 --shards 256,768 --per-episode 4 \
      --out data/droid101_test.npz --delete-raw

Downloads a few TFRecord shards (public, over HTTPS) of gs://gresearch/robotics/droid_100 (the 100-episode
sample, 31 shards) or gs://gresearch/robotics/droid/1.0.1 (the full release: 2048 shards of ~0.6-1.2 GB,
~47 episodes each) into data/<dataset>_raw/, parses the tf.train.Example episodes with a minimal protobuf
reader, and writes an npz: exterior/wrist images (180x320 JPEG-decoded uint8), joint/gripper state and the
language instruction for a few evenly spaced steps per episode (the first non-empty of language_instruction,
_2, _3; episodes without any are skipped).
"""

from __future__ import annotations

import argparse
import io
import pathlib
import struct
import urllib.request

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASETS = {  # name -> (base URL, shard file name template)
    "droid_100": ("https://storage.googleapis.com/gresearch/robotics/droid_100/1.0.0/",
                  "r2d2_faceblur-train.tfrecord-{:05d}-of-00031"),
    "droid_101": ("https://storage.googleapis.com/gresearch/robotics/droid/1.0.1/",
                  "droid_101-train.tfrecord-{:05d}-of-02048"),
}
INSTRUCTION_KEYS = ("steps/language_instruction", "steps/language_instruction_2", "steps/language_instruction_3")
PREFIX = "steps/observation/"


def _varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _fields(buf: memoryview):
    pos, n = 0, len(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 1:
            val, pos = buf[pos : pos + 8], pos + 8
        elif wire == 2:
            length, pos = _varint(buf, pos)
            val, pos = buf[pos : pos + length], pos + length
        elif wire == 5:
            val, pos = buf[pos : pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield num, wire, val


def _feature(buf: memoryview):
    for num, _, lst in _fields(buf):  # Feature: bytes_list = 1, float_list = 2, int64_list = 3
        if num == 1:
            return [bytes(v) for f, _, v in _fields(lst) if f == 1]
        if num == 2:
            vals: list[float] = []
            for f, w, v in _fields(lst):
                if f == 1:
                    vals.extend(np.frombuffer(bytes(v), "<f4").tolist())
            return np.asarray(vals, np.float32)
        if num == 3:
            vals = []
            for f, w, v in _fields(lst):
                if f == 1 and w == 2:
                    p = 0
                    while p < len(v):
                        x, p = _varint(v, p)
                        vals.append(x)
                elif f == 1:
                    vals.append(v)
            return np.asarray(vals, np.int64)
    return []


def parse_example(record: bytes) -> dict:
    out = {}
    for num, _, features in _fields(memoryview(record)):  # Example.features = 1
        if num != 1:
            continue
        for num2, _, entry in _fields(features):  # Features.feature (map entries) = 1
            if num2 != 1:
                continue
            key = value = None
            for num3, _, v in _fields(entry):
                if num3 == 1:
                    key = bytes(v).decode()
                elif num3 == 2:
                    value = v
            if key is not None and value is not None:
                out[key] = _feature(value)
    return out


def tfrecords(path: pathlib.Path):
    with open(path, "rb") as f:
        while header := f.read(12):
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            f.read(4)  # data crc
            yield data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=sorted(DATASETS), default="droid_100")
    p.add_argument("--shards", default="6,9,19,29,0")
    p.add_argument("--per-episode", type=int, default=3)
    p.add_argument("--raw", default=None, help="default: data/<dataset>_raw")
    p.add_argument("--out", default=str(ROOT / "data/droid_frames.npz"))
    p.add_argument("--delete-raw", action="store_true", help="delete each shard after parsing it")
    args = p.parse_args()
    base, template = DATASETS[args.dataset]
    raw = pathlib.Path(args.raw or ROOT / f"data/{args.dataset}_raw")
    raw.mkdir(parents=True, exist_ok=True)
    frames = {"exterior": [], "wrist": [], "joint_position": [], "gripper_position": [], "prompt": [], "source": []}
    for shard in (int(s) for s in args.shards.split(",")):
        name = template.format(shard)
        path = raw / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(base + name, tmp)
            tmp.replace(path)
        for ep_idx, record in enumerate(tfrecords(path)):
            ex = parse_example(record)
            n = len(ex.get(PREFIX + "exterior_image_1_left", []))
            instr = []
            for key in INSTRUCTION_KEYS:
                instr = [s.decode("utf-8", "replace").strip() for s in ex.get(key, [])]
                if instr and instr[0]:
                    break
            if n == 0 or not instr or not instr[0]:
                continue
            joints = np.asarray(ex[PREFIX + "joint_position"], np.float64).reshape(n, 7)
            gripper = np.asarray(ex[PREFIX + "gripper_position"], np.float64).reshape(n, 1)
            for k in range(args.per_episode):
                t = int((k + 1) * n / (args.per_episode + 1))
                dec = lambda key, ex=ex, t=t: np.asarray(Image.open(io.BytesIO(ex[PREFIX + key][t])).convert("RGB"))  # noqa: E731
                frames["exterior"].append(dec("exterior_image_1_left"))
                frames["wrist"].append(dec("wrist_image_left"))
                frames["joint_position"].append(joints[t])
                frames["gripper_position"].append(gripper[t])
                frames["prompt"].append(instr[t] or instr[0])
                frames["source"].append(f"{name}#{ep_idx}@{t}/{n}")
        print(f"{name}: {len(frames['prompt'])} frames so far", flush=True)
        if args.delete_raw:
            path.unlink()
    out = {k: np.asarray(v) for k, v in frames.items()}
    np.savez_compressed(args.out, **out)
    print(f"{len(out['prompt'])} frames from {len(set(s.split('@')[0] for s in out['source']))} episodes -> {args.out}")
    for s, pr in list(zip(out["source"], out["prompt"]))[:: args.per_episode]:
        print(" ", s, "|", pr)


if __name__ == "__main__":
    main()
