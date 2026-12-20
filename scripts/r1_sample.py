"""R1 samples: action chunks from fast lanes on the fixed R1 frame set, for scripts/dist_gate.py (GPU).

  scripts/gpu_run.sh python scripts/r1_sample.py --arms ref,null
  scripts/gpu_run.sh python scripts/r1_sample.py --configs "schedule=euler5;tokens=camera0" --wrong-prompt
  .venv/bin/python -I scripts/dist_gate.py compare results/r1/ref__*.npz results/r1/cand__<label>__*.npz \\
      --null results/r1/null__*.npz

Frame set (fixed in advance): the first --clean frames of the DROID 1.0.1 test split (episodes disjoint from the
dev split used for calibration and fitting), plus --per-kind of them (every 4th clean frame: one per episode) under
each perturbation of pi05_vllm/perturb.py, applied to the raw frames before the client's resize_with_pad.
--samples action chunks per frame and arm:
  ref           lossless fast lane, noise seeds A
  null          lossless fast lane, noise seeds B (an independent reference draw: what "no change" looks like)
  cand          a LossyConfig, noise seeds B (the null's noises, so cand - null differences come from the lever)
  wrong_prompt  lossless lane given another episode's instruction (a must-fail anchor), noise seeds B
--kinds paste --no-clean (2026-12-19): a frame set of the scene kinds alone (pi05_vllm/perturb.py SCENE_KINDS), for a separate --out-dir.
Each arm goes to <out-dir>/<arm>__<label>__<digest>.npz: robot [F, S, 15, 8] float32 (robot-space actions after the
codec's unnormalisation), episode [F], kind [F] ("clean" or the perturbation), frame [F] (index in --data);
existing files are kept unless --force. Lanes sample with infer_many (the prefix once per frame); for random:N
token anchors that means one token draw per frame.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys
import time
import traceback
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEEDS = {"A": 100_000, "B": 200_000}


def slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9.=+-]+", "_", label.replace(",", "+"))


def donor_of(i: int, keys: list[str]) -> int:
    """Another episode's clean frame for frame i, half the set away (as the wrong-prompt anchor picks): the paste kind's source."""
    n = len(keys)
    j = (i + n // 2) % n
    for _ in range(n):
        if keys[j] != keys[i]:
            return j
        j = (j + 1) % n
    raise ValueError("paste: every frame of the set is from one episode")


def frame_set(data: str, clean: int, per_kind: int, kinds: tuple[str, ...] | None = None, with_clean: bool = True, stride: int = 4):
    """[(obs, kind, frame index, episode id)] in a fixed order: clean frames, then each perturbation kind (KINDS unless kinds is given; a
    scene kind of SCENE_KINDS takes another episode's frame as well). with_clean=False: the kinds' frames only (a separate run, 2026-12-19).
    stride: a kind's frames are every stride-th clean frame, the first per_kind (4: one per episode, R1's; 1 with per_kind 512: all the
    clean frames, as the scene arms since 2026-12-19, afternoon: at 128 frames even the null failed R1's mean-shift row)."""
    from pi05_vllm.perturb import KINDS, SCENE_KINDS, paste_observation, perturb_observation
    from pi05_vllm.samples import droid_frames

    frames = droid_frames(data)
    with np.load(data) as z:
        sources = [str(s) for s in z["source"]]
    clean = min(clean, len(frames))
    keys = [s.split("@")[0] for s in sources[:clean]]
    ep_id = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    items = [(frames[i], "clean", i, ep_id[keys[i]]) for i in range(clean)] if with_clean else []
    picks = list(range(0, clean, stride))[:per_kind]
    for kind in KINDS if kinds is None else kinds:
        for i in picks:
            seed = zlib.crc32(f"{kind}:{i}".encode())
            if kind in SCENE_KINDS:
                obs = paste_observation(frames[i], frames[donor_of(i, keys)], seed)
            else:
                obs = perturb_observation(frames[i], kind, seed)
            items.append((obs, kind, i, ep_id[keys[i]]))
    return items, frames, keys


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_test.npz"))
    p.add_argument("--clean", type=int, default=512)
    p.add_argument("--per-kind", type=int, default=128)
    p.add_argument("--stride", type=int, default=4, help="a kind's frames: every stride-th clean frame (1 with --per-kind 512: all of them)")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--arms", default="", help="comma list of: ref, null")
    p.add_argument("--configs", default="", help="';'-separated LossyConfig specs, one cand arm each")
    p.add_argument("--wrong-prompt", action="store_true", help="add the wrong-prompt anchor arm")
    p.add_argument("--kinds", default="", help="comma list of perturbation kinds instead of perturb.KINDS (e.g. paste)")
    p.add_argument("--no-clean", action="store_true", help="the kinds' frames only")
    p.add_argument("--out-dir", default=str(ROOT / "results/r1"))
    p.add_argument("--engine", choices=("fast", "edge"), default="fast",
                   help="fast: vLLM-loaded Pi05FastPath (default); edge: standalone zero-vLLM EdgeEngine")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in ("ref", "null") for a in arms):
        raise SystemExit(f"--arms takes ref and/or null, got {arms}")
    configs = [c for c in args.configs.split(";") if c]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from pi05_vllm.codec import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.openpi_compat import image_to_uint8
    from pi05_vllm.samples import client_side

    kinds = tuple(k for k in args.kinds.split(",") if k) or None
    items, frames, keys = frame_set(args.data, args.clean, args.per_kind, kinds, not args.no_clean, args.stride)
    if args.wrong_prompt and args.no_clean:
        raise SystemExit("--wrong-prompt needs the clean frames")
    lossless = LossyConfig()
    jobs = [(a, lossless, "A" if a == "ref" else "B", False) for a in arms]
    jobs += [("cand", LossyConfig.parse(c), "B", False) for c in configs]
    if args.wrong_prompt:
        jobs.append(("wrong_prompt", lossless, "B", True))

    def path_of(arm, cfg, wrong):
        label = "wrong_prompt" if wrong else cfg.label()
        return out_dir / f"{arm}__{slug(label)}__{cfg.digest()}.npz"

    todo = [j for j in jobs if args.force or not path_of(j[0], j[1], j[3]).exists()]
    for arm, cfg, _, wrong in jobs:
        print(("reuse " if (arm, cfg, _, wrong) not in todo else "todo  ") + str(path_of(arm, cfg, wrong)), flush=True)
    if not todo:
        return

    t0 = time.time()
    if args.engine == "edge":
        from pi05_vllm.edge import EdgeEngine

        codec = Pi05DroidCodec(args.model)
        img_size = int(codec.hf_config.vision_config.image_size)
        llm = None
        lane_cache: dict = {}
    else:
        from pi05_vllm.engine import make_llm
        from pi05_vllm.fastpath import Pi05FastPath

        llm = make_llm(args.model)
        codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
        ref_lane = Pi05FastPath.from_llm(llm)
        img_size = ref_lane.image_size
        lane_cache = {lossless.digest(): ref_lane}
    print(f"engine={args.engine} {time.time() - t0:.0f} s; {len(items)} frames x {args.samples} samples per arm", flush=True)

    def prep_obs(o: dict) -> tuple[list[np.ndarray], list[int]]:
        spec = codec.prompt(codec.observation(o))
        return [image_to_uint8(im, img_size) for im in spec["multi_modal_data"]["image"]], spec["prompt_token_ids"]

    sent = [client_side(obs) for obs, *_ in items]
    prepped = [prep_obs(o) for o in sent]
    # wrong_prompt: the instruction of the frame half the set away, from another episode with another text.
    n_clean = sum(1 for _, k, _, _ in items if k == "clean")
    wrong_ids = []
    for (obs, kind, fi, ep), o in zip(items, sent) if args.wrong_prompt else ():
        j = (fi + n_clean // 2) % n_clean
        while keys[j] == keys[fi] or str(frames[j]["prompt"]) == str(obs["prompt"]):
            j = (j + 1) % n_clean
        wrong_ids.append(prep_obs({**o, "prompt": str(frames[j]["prompt"])})[1])
    episode = np.asarray([ep for *_, ep in items])
    kind = np.asarray([k for _, k, _, _ in items])
    frame = np.asarray([fi for _, _, fi, _ in items])
    failed = []
    for arm, cfg, seeds, wrong in todo:
        path = path_of(arm, cfg, wrong)
        try:  # one broken arm must not cost the others
            lane = lane_cache.get(cfg.digest())
            if lane is None:
                if args.engine == "edge":
                    import torch

                    lane_cache.clear()
                    torch.cuda.empty_cache()
                    lane = lane_cache[cfg.digest()] = EdgeEngine(args.model, lossy=cfg)
                else:
                    lane = lane_cache[cfg.digest()] = Pi05FastPath.from_llm(llm, lossy=cfg)
            robot = np.empty((len(items), args.samples, lane.horizon, codec.robot_action_dim), dtype=np.float32)
            t1 = time.time()
            for f, (imgs, ids) in enumerate(prepped):
                nz = np.random.default_rng((SEEDS[seeds], f)).standard_normal(
                    (args.samples, lane.horizon, lane.action_dim), dtype=np.float32)
                robot[f] = codec.actions(lane.infer_many(imgs, wrong_ids[f] if wrong else ids, nz))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print(f"FAILED {path.name}", flush=True)
            failed.append(path.name)
            continue
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, robot=robot, episode=episode, kind=kind, frame=frame, label=path.name.split("__")[1],
                 digest=cfg.digest(), seeds=seeds, samples=args.samples, data=args.data)
        tmp.replace(path)
        fb = getattr(lane, "fallback_calls", 0)
        print(f"{path.name}: {time.time() - t1:.0f} s, fallback calls {fb}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} arm(s) failed: {failed}")


if __name__ == "__main__":
    main()
