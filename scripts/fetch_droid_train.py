#!/usr/bin/env python
"""DROID training frames for the distilled add-ons (pi05_train/), from the public DROID 1.0.1 RLDS release.

  python3 -I scripts/fetch_droid_train.py --shards 100:2000:40 --per-episode 16 --out data/droid_train

Like scripts/fetch_droid_frames.py (same minimal TFRecord/protobuf reader, no TensorFlow), but for volume: the
camera frames stay JPEG-encoded as DROID stores them (~15 KB each instead of 173 KB decoded), shards download in
parallel with parsing and are deleted once parsed, and every shard becomes its own npz (data/droid_train/<shard>.npz),
so an interrupted run resumes. Per kept frame: exterior and left-wrist JPEG bytes (packed: *_jpeg blob + *_off
offsets), joint (7) and gripper (1) positions, the language instruction, and its source "<shard>#<episode>@<t>/<n>".

The R1 gate's episodes come from shards 0, 256, ..., 1792 (data/droid101_{dev,test}.npz); those are refused here.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import pathlib
import sys
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_droid_frames import DATASETS, INSTRUCTION_KEYS, PREFIX, parse_example, tfrecords  # noqa: E402

GATE_SHARDS = {0, 256, 512, 768, 1024, 1280, 1536, 1792}


def parse_shards(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if ":" in part:
            a, b, *s = (int(x) for x in part.split(":"))
            out += list(range(a, b, s[0] if s else 1))
        elif part:
            out.append(int(part))
    return out


def object_md5(url: str) -> str:
    """The object's base64 MD5 from the GCS JSON API (public bucket, metadata only)."""
    import json
    import urllib.parse

    rest = url.split("storage.googleapis.com/", 1)[1]
    bucket, name = rest.split("/", 1)
    api = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}?fields=md5Hash"
    with urllib.request.urlopen(api) as r:
        return json.load(r)["md5Hash"]


def file_md5(path: pathlib.Path) -> str:
    import base64
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def download(url: str, path: pathlib.Path) -> pathlib.Path:
    """Download to <name>.part (unique per shard), check the MD5 against GCS, then rename."""
    if not path.exists():
        tmp = path.parent / (path.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        want, got = object_md5(url), file_md5(tmp)
        if want != got:
            tmp.unlink()
            raise IOError(f"{path.name}: MD5 {got} != {want}")
        tmp.replace(path)
    return path


def pack(blobs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    off = np.zeros(len(blobs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in blobs])
    return np.frombuffer(b"".join(blobs), np.uint8).copy(), off


def convert(path: pathlib.Path, per_episode: int, out: pathlib.Path) -> tuple[int, int]:
    f = {"ext": [], "wrist": [], "joint": [], "gripper": [], "prompt": [], "source": []}
    episodes = 0
    for ep_idx, record in enumerate(tfrecords(path)):
        ex = parse_example(record)
        n = len(ex.get(PREFIX + "exterior_image_1_left", []))
        instr = []
        for key in INSTRUCTION_KEYS:
            instr = [s.decode("utf-8", "replace").strip() for s in ex.get(key, [])]
            if instr and instr[0]:
                break
        if n < 2 or not instr or not instr[0]:
            continue
        episodes += 1
        joints = np.asarray(ex[PREFIX + "joint_position"], np.float64).reshape(n, 7)
        gripper = np.asarray(ex[PREFIX + "gripper_position"], np.float64).reshape(n, 1)
        for k in range(per_episode):
            t = int((k + 0.5) * n / per_episode)
            f["ext"].append(bytes(ex[PREFIX + "exterior_image_1_left"][t]))
            f["wrist"].append(bytes(ex[PREFIX + "wrist_image_left"][t]))
            f["joint"].append(joints[t])
            f["gripper"].append(gripper[t])
            f["prompt"].append(instr[t] if t < len(instr) and instr[t] else instr[0])
            f["source"].append(f"{path.name}#{ep_idx}@{t}/{n}")
    ext, ext_off = pack(f["ext"])
    wrist, wrist_off = pack(f["wrist"])
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, ext_jpeg=ext, ext_off=ext_off, wrist_jpeg=wrist, wrist_off=wrist_off,
             joint=np.asarray(f["joint"]), gripper=np.asarray(f["gripper"]),
             prompt=np.asarray(f["prompt"]), source=np.asarray(f["source"]))
    tmp.replace(out)
    return episodes, len(f["prompt"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", default="100:2000:40", help="a:b[:step] ranges and single ids, comma-separated")
    p.add_argument("--per-episode", type=int, default=16)
    p.add_argument("--out", default=str(ROOT / "data/droid_train"))
    p.add_argument("--parallel", type=int, default=3, help="concurrent shard downloads")
    p.add_argument("--keep-raw", action="store_true")
    args = p.parse_args()
    shards = parse_shards(args.shards)
    bad = sorted(set(shards) & GATE_SHARDS)
    if bad:
        p.error(f"shards {bad} hold the R1 gate's episodes")
    base, template = DATASETS["droid_101"]
    out_dir = pathlib.Path(args.out)
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo = [s for s in shards if not (out_dir / f"{s:05d}.npz").exists()]
    print(f"{len(shards)} shards, {len(shards) - len(todo)} done, {len(todo)} to fetch", flush=True)
    tot_ep = tot_fr = 0
    with cf.ThreadPoolExecutor(args.parallel) as pool:
        # A sliding window: at most --parallel shards downloading or waiting on disk ahead of the parser.
        pending, upcoming = {}, iter(todo)

        def submit_next():
            nxt = next(upcoming, None)
            if nxt is not None:
                pending[nxt] = pool.submit(download, base + template.format(nxt), raw / template.format(nxt))

        for _ in range(args.parallel):
            submit_next()
        for s in todo:
            path = pending.pop(s).result()
            submit_next()
            ep, fr = convert(path, args.per_episode, out_dir / f"{s:05d}.npz")
            tot_ep, tot_fr = tot_ep + ep, tot_fr + fr
            if not args.keep_raw:
                path.unlink()
            print(f"shard {s}: {ep} episodes, {fr} frames (total {tot_ep} episodes, {tot_fr} frames)", flush=True)


if __name__ == "__main__":
    main()
