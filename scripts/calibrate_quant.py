#!/usr/bin/env python
"""Calibrate and write quantisation artifacts (Phase 4 of the plan; GPU, through scripts/gpu_run.sh).

  scripts/gpu_run.sh --time 01:30:00 python scripts/calibrate_quant.py --recipes q1,q2,q2r,q2ra,q3r,rtn4e

Recipes (pi05_vllm/quant_apply.py RECIPES) that share their exact transforms share one calibration pass:
  1. swap the transformed, unquantised weights into the model (norm folding, Hadamard rotation of the prefix
     residual stream; nothing for recipes without transforms) and check the lane's outputs barely move;
  2. run the calibration frames eagerly through a fast lane (default patches=letterbox, the base of every rung) with
     forward pre-hooks on every target linear, accumulating E[x x^T] (GPTQ targets) and E[x] (bias correction) over
     valid rows only: SigLIP patches, prefix rows up to the true prompt length, the expert's 15 rows at every step of
     every noise sample (the expert runs its unfused module-call path here);
  3. quantise every target from fp32 masters of the transformed weights (RTN or GPTQ as the recipe says) and write
     results/quant/<recipe>.{json,safetensors}, with each tensor's relative output error tr(D H D^T) / tr(W H W^T).
Finally every artifact is activated through its own lane and compared with bf16 on a few frames (same noise).
Calibration data: --frames dev frames (data/droid101_dev.npz; the R1 frames come from the test split) plus
--perturbed perturbed copies (pi05_vllm/perturb.py kinds in turn), as the plan prescribes (#75, #77).
Other checkpoints: an artifact holds one checkpoint's weights (quant_apply refuses it on another), so name them apart:
  scripts/calibrate_quant.py --model checkpoints/pi05_libero_vllm --source libero --data data/libero_frames.npz \
      --calib-trials 0,2 --calib-lossy lossless --recipes q1a --suffix _libero          # -> results/quant/q1a_libero
(LIBERO frames: recorded by the reference arm of bench/libero_job.sh, merged by scripts/libero_frames.py; 224x224
renders without letterbox padding, hence lossless calibration lanes.)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import pathlib
import sys
import time
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def calibration_observations(data: str, n_clean: int, n_perturbed: int, source: str = "droid",
                             trials: tuple[int, int] | None = None) -> tuple[list[dict], list[str]]:
    """Observation dicts as the client sends them (DROID: resized with padding here; LIBERO: recorded as sent)."""
    from pi05_vllm.perturb import CAMERA_KEYS, KINDS, LIBERO_CAMERA_KEYS, perturb_observation
    from pi05_vllm.samples import client_side, droid_frames, libero_frames

    if source == "libero":
        frames, keys = libero_frames(data, trials), LIBERO_CAMERA_KEYS
        if len(frames) > n_clean:  # spread over the recorded episodes rather than the first ones
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, n_clean).round().astype(int)]
    else:
        frames, keys = droid_frames(data)[:n_clean], CAMERA_KEYS
    obs, kinds = list(frames), ["clean"] * len(frames)
    picks = np.linspace(0, len(frames) - 1, n_perturbed).round().astype(int) if n_perturbed else []
    for j, i in enumerate(picks):
        kind = KINDS[j % len(KINDS)]
        obs.append(perturb_observation(frames[i], kind, zlib.crc32(f"calib:{kind}:{i}".encode()), keys))
        kinds.append(kind)
    if source != "libero":
        obs = [client_side(o) for o in obs]
    return obs, kinds


class Stats:
    """Per target module: sum of x x^T (fp32, GPU) if needed, sum of x (fp64), row count."""

    def __init__(self, k: int, device, hessian: bool):
        import torch

        self.H = torch.zeros(k, k, dtype=torch.float32, device=device) if hessian else None
        self.s = torch.zeros(k, dtype=torch.float64, device=device)
        self.n = 0

    def add(self, x) -> None:
        xf = x.reshape(-1, x.shape[-1]).float()
        if self.H is not None:
            self.H.addmm_(xf.T, xf)
        self.s += xf.sum(0, dtype=self.s.dtype)
        self.n += xf.shape[0]

    def hessian(self):
        return self.H / max(self.n, 1)

    def mean(self):
        return (self.s / max(self.n, 1)).float()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=512)
    p.add_argument("--perturbed", type=int, default=256)
    p.add_argument("--noises", type=int, default=2, help="expert noise samples per frame")
    p.add_argument("--recipes", default="q1,q2,q2r,q2ra,q3r,rtn4e")
    p.add_argument("--source", default="droid", choices=("droid", "libero"), help="observation format of --data")
    p.add_argument("--calib-trials", default=None, help="libero: first,last trial indices to calibrate on")
    p.add_argument("--suffix", default="", help="artifact names are <recipe><suffix> (e.g. _libero)")
    p.add_argument("--calib-lossy", default="patches=letterbox")
    p.add_argument("--engine", default="auto", choices=("auto", "torch", "fast"),
                   help="calibration backend: 'torch' uses pure-PyTorch Pi05Torch (zero vLLM, supports asym192 & "
                        "int8_channel); 'fast' uses vLLM Pi05FastPath (needed for fold/rotate transforms); 'auto' "
                        "selects 'torch' whenever vLLM is absent or no fold/rotate transform is requested")
    p.add_argument("--device", default="cuda", help="device for --engine torch (default: cuda)")
    p.add_argument("--gptq-block", type=int, default=128)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--check-frames", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "results/phase4_calib.json"))
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch

    from pi05_vllm import quant_apply as qa
    from pi05_vllm.lossy import LossyConfig

    names = [r for r in args.recipes.split(",") if r]
    if not re.fullmatch(r"[a-z0-9_]*", args.suffix):
        raise SystemExit(f"--suffix must match [a-z0-9_]*, got {args.suffix!r}")
    for n in names:
        if n not in qa.RECIPES:
            raise SystemExit(f"unknown recipe {n!r}; known: {sorted(qa.RECIPES)}")
    has_transforms = any(qa.RECIPES[n]["transforms"] for n in names)
    engine_mode = args.engine
    if engine_mode == "auto":
        try:
            import vllm  # noqa: F401

            has_vllm = True
        except ImportError:
            has_vllm = False
        engine_mode = "fast" if (has_transforms and has_vllm) else ("torch" if not has_transforms else "fast")
    if engine_mode == "torch":
        if has_transforms:
            raise SystemExit("--engine torch does not support fold/rotate recipes; use --engine fast with vLLM")
        _calibrate_torch(args, names)
        return

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import PROP_BIAS
    from pi05_vllm.quant_formats import decode, gptq, nvfp4_global_scale, rtn, weighted_error

    t0 = time.time()
    llm = make_llm(args.model)
    config = llm.llm_engine.model_config.hf_config
    for n in names:
        if problems := qa.recipe_formats_ok(qa.RECIPES[n], config):
            raise SystemExit(f"recipe {n}: {problems}")
    codec = Pi05DroidCodec(args.model, config)
    calib_cfg = LossyConfig.parse(args.calib_lossy)
    if calib_cfg.weights != "bf16":
        raise SystemExit("--calib-lossy must use bf16 weights")
    lane = Pi05FastPath.from_llm(llm, lossy=calib_cfg)
    policy = FastDroidPolicy(lane, codec)
    model, expert = lane.model, lane.expert
    reader = qa.CheckpointReader(args.model)
    n_text, n_vit = config.text_config.num_hidden_layers, config.vision_config.num_hidden_layers
    trials = tuple(int(x) for x in args.calib_trials.split(",")) if args.calib_trials else None
    obs, kinds = calibration_observations(args.data, args.frames, args.perturbed, args.source, trials)
    prepped = [policy.prepare(o) for o in obs]
    print(f"engine {time.time() - t0:.0f} s; {len(prepped)} calibration frames ({kinds.count('clean')} clean)", flush=True)

    def noise_for(f: int, s: int) -> np.ndarray:
        return np.random.default_rng((30_000, f, s)).standard_normal((lane.horizon, lane.action_dim), dtype=np.float32)

    def stage(imgs, ids, noise) -> int:
        t = len(ids)
        tb = lane.bucket(t)
        for k in range(lane.num_images):
            np.copyto(lane.np_pixels[k], imgs[k], casting="no")
        lane.np_ids[:t] = ids
        lane.np_ids[t:tb] = 0
        lane.np_len[0], lane.np_len[1] = lane.n_img + t, lane.img_tokens + t
        lane.np_noise[:] = noise
        lane.d_in.copy_(lane.h_in)
        return tb

    def replay(imgs, ids, noise) -> np.ndarray:
        """lane.infer without its weights check (the calibration swaps weights the lane does not know about)."""
        tb = stage(imgs, ids, noise)
        if tb not in lane.graphs:
            lane.graphs[tb] = lane._capture(lambda tb=tb: lane._forward(tb))
            stage(imgs, ids, noise)
        lane.graphs[tb].replay()
        return lane.pooler.actions.float().cpu().numpy()

    check_idx = list(range(0, len(prepped), max(1, len(prepped) // args.check_frames)))[: args.check_frames]
    with torch.inference_mode():
        lane.capture(sorted({len(ids) for _, ids in prepped}))
        base = {f: replay(*prepped[f], noise_for(f, 0)) for f in check_idx}

    def rel_l2(a, b) -> float:
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

    summary = {"recipes": {}, "frames": len(prepped), "calib_lossy": calib_cfg.label(), "noises": args.noises}
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(json.dumps(qa.RECIPES[n]["transforms"], sort_keys=True), []).append(n)

    for tkey, members in groups.items():
        transforms = json.loads(tkey)
        recipes = {n: qa.RECIPES[n] for n in members}
        targets = {}  # module path -> (class, needs hessian)
        for r in recipes.values():
            for cls, (fmt, method) in r["weights"].items():
                for _, path in qa.target_modules(config, [cls]):
                    prev = targets.get(path, (cls, False))
                    targets[path] = (cls, prev[1] or method == "gptq")
        target_params = {path + suffix for path in targets for suffix in (".weight", ".bias")}
        t1 = time.time()
        masters: dict[str, torch.Tensor] = {}
        if transforms:
            swapped = {}
            for pname, t in qa.transform_tensors(reader, transforms, n_text, n_vit):
                swapped[pname] = t.to(torch.bfloat16)
                if pname in target_params:
                    masters[pname] = t.float()
            qa.apply_tensors(model, f"calib:{tkey}", swapped)
            del swapped
        else:
            qa.restore(model)
        with torch.inference_mode():
            moved = max(rel_l2(replay(*prepped[f], noise_for(f, 0)), base[f]) for f in check_idx)
        print(f"[{','.join(members)}] transforms {transforms or 'none'}: {time.time() - t1:.0f} s, "
              f"max rel L2 vs bf16 {moved:.2e}", flush=True)

        # ---- statistics
        stats: dict[str, Stats] = {}
        hooks = []
        valid = {"rows": None}
        for path, (cls, need_h) in targets.items():
            mod = model.get_submodule(path)
            k = mod.weight.shape[1]
            stats[path] = st = Stats(k, mod.weight.device, need_h)
            prefix_cls = cls.startswith("prefix")

            def hook(m, a, st=st, prefix_cls=prefix_cls, valid=valid):
                x = a[0]
                if prefix_cls:
                    x = x[: valid["rows"]]
                st.add(x)

            hooks.append(mod.register_forward_pre_hook(hook))
        fused, skinny = expert.fused_norm, expert.skinny
        expert.fused_norm, expert.skinny = False, False  # module calls in every expert linear
        skipped = 0
        t1 = time.time()
        # lever prop: the expert's key bias on the image slots, as the lane's graphs run it (the prefix attention
        # belongs to the lane and has it already); the schedule stays the expert's default, as before
        key_bias = (expert.attn.using_key_bias(lane.n_img, PROP_BIAS) if lane.lossy.prop_expert
                    else contextlib.nullcontext())
        try:
            with torch.inference_mode(), key_bias:
                for f, (imgs, ids) in enumerate(prepped):
                    tb = stage(imgs, ids, noise_for(f, 0))
                    if lane.fallback is not None and lane.padding_has_content():
                        skipped += 1
                        continue
                    valid["rows"] = lane.n_img + len(ids)
                    lane._prefix_layers(lane._embed(tb), tb)
                    for s in range(args.noises):
                        lane.noise.copy_(torch.from_numpy(noise_for(f, s)))
                        lane.pooler._run_loop(prefix_len=lane.slot_len, noise=lane.noise, position_offset=lane.pos_len)
                    if f % 64 == 63:
                        torch.cuda.synchronize()
                        print(f"  calibration frame {f + 1}/{len(prepped)} ({time.time() - t1:.0f} s)", flush=True)
                torch.cuda.synchronize()
        finally:
            for h in hooks:
                h.remove()
            expert.fused_norm, expert.skinny = fused, skinny
        print(f"  statistics: {time.time() - t1:.0f} s, {skipped} frames skipped (letterbox fallback)", flush=True)
        silent = [path for path, st in stats.items() if st.n == 0]
        if silent:
            raise RuntimeError(f"calibration hooks never fired for {len(silent)} modules, e.g. {silent[:3]}")

        # ---- quantise
        def quantize(recipe: dict, masters_map: dict[str, torch.Tensor], stats_map: dict[str, Stats]) -> tuple[dict, dict]:
            out, errors = {}, {}
            for cls, (fmt, method) in recipe["weights"].items():
                for _, path in qa.target_modules(config, [cls]):
                    pname = path + ".weight"
                    mod = model.get_submodule(path)
                    w = masters_map.get(pname)
                    if w is None:
                        w = qa.fused_checkpoint_tensor(reader, pname, torch.float32)
                    w = w.to(mod.weight.device)
                    st = stats_map[path]
                    entry = {"format": fmt, "method": method, "class": cls}
                    if fmt == "nvfp4":  # what gptq/encode used: kernels need the E4M3 block codes = scales / g
                        entry["global_scale"] = float(nvfp4_global_scale(w))
                    bias_name = path + ".bias" if getattr(mod, "bias", None) is not None else None
                    if method == "gptq":
                        codes, scales = gptq(w, st.hessian(), fmt, block=args.gptq_block, damp=args.damp)
                    else:
                        b = None
                        if bias_name is not None:
                            b = masters_map.get(bias_name)
                            b = (b if b is not None else qa.fused_checkpoint_tensor(reader, bias_name)).to(w.device)
                        codes, scales, b_new = rtn(w, fmt, mean_input=st.mean() if b is not None else None, bias=b)
                        if b_new is not None:
                            entry.update(bias=b_new.to(torch.bfloat16), bias_name=bias_name)
                    q = decode(codes, scales, fmt, torch.float32)
                    if st.H is not None:
                        h = st.hessian()
                        entry["rel_out_err"] = weighted_error(w, q, h) / max(
                            weighted_error(w, torch.zeros_like(w), h), 1e-30)
                    entry["rel_fro_err"] = float((q - w).norm() / w.norm())
                    out[pname] = {"codes": codes, "scales": scales, **entry}
                    errors[pname] = {k: v for k, v in entry.items() if k.startswith("rel_")}
            return out, errors

        written: dict[str, tuple[str, dict, dict]] = {}  # weight map json -> (first artifact, tensors, errors)
        for name, recipe in recipes.items():
            t1 = time.time()
            wkey = json.dumps(recipe["weights"], sort_keys=True)
            first = None
            if wkey in written:  # same codes as an artifact of this pass (e.g. q2ra = q2r + activation hooks)
                first, out, errors = written[wkey]
            else:
                with torch.inference_mode():
                    out, errors = quantize(recipe, masters, stats)
                written[wkey] = (name, out, errors)
            meta = qa.save_artifact(name + args.suffix, recipe, args.model, out,
                                    same_codes_as=None if first is None else first + args.suffix, extra={
                "calibration": {"frames": len(prepped), "skipped": skipped, "clean": kinds.count("clean"),
                                "data": args.data, "calib_lossy": calib_cfg.label(), "noises": args.noises,
                                "gptq_block": args.gptq_block, "damp": args.damp},
                "transform_rel_l2_max": moved})
            worst = sorted(errors.items(), key=lambda kv: -kv[1].get("rel_out_err", kv[1]["rel_fro_err"]))[:5]
            summary["recipes"][name] = {"artifact": name + args.suffix, "digest": meta["digest"],
                                        "seconds": time.time() - t1,
                                        "transform_rel_l2_max": moved, "worst_tensors": worst, "codes_of": first,
                                        "mean_rel_out_err": float(np.mean([e["rel_out_err"] for e in errors.values()
                                                                            if "rel_out_err" in e] or [np.nan]))}
            print(f"  {name}: digest {meta['digest']}, {len(out)} tensors, {time.time() - t1:.0f} s; worst "
                  f"{worst[:2]}", flush=True)
        del written
        del stats, masters
        torch.cuda.empty_cache()

    # ---- each artifact through its own lane vs bf16 (same noise)
    qa.restore(model)
    for name in names:
        cand = Pi05FastPath.from_llm(llm, lossy=LossyConfig(patches=calib_cfg.patches, weights=name + args.suffix))
        diffs = [rel_l2(cand.infer(*prepped[f], noise=noise_for(f, 0)), base[f]) for f in check_idx]
        summary["recipes"][name]["lane_rel_l2_vs_bf16"] = {"mean": float(np.mean(diffs)), "max": float(np.max(diffs))}
        print(f"{name}: lane rel L2 vs bf16 mean {np.mean(diffs):.3e} max {np.max(diffs):.3e}", flush=True)
    again = [rel_l2(lane.infer(*prepped[f], noise=noise_for(f, 0)), base[f]) for f in check_idx]
    summary["bf16_restored_max_rel_l2"] = float(np.max(again))
    print(f"bf16 lane after restore: max rel L2 {np.max(again):.1e} (must be 0)", flush=True)
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {args.out} ({time.time() - t0:.0f} s)")


def _torch_hook_name(path: str) -> str:
    """Map a fused quant_apply module path to one Pi05Torch.lin name sharing its exact input tensor."""
    if path.endswith(".self_attn.qkv_proj"):
        # Use k_proj for prefix (runs even on kv-only layers) and q_proj for SigLIP/expert.
        return path[: -len("qkv_proj")] + ("k_proj" if path.startswith("prefix_lm.") else "q_proj")
    if path.endswith(".mlp.gate_up_proj"):
        return path[: -len("gate_up_proj")] + "gate_proj"
    return path


def _has_checkpoint_bias(reader, path: str, fused_map: dict[str, tuple[str, ...]]) -> bool:
    for fused, parts in fused_map.items():
        if path.endswith("." + fused):
            return (path[: -len(fused)] + parts[0] + ".bias") in reader
    return (path + ".bias") in reader


def _calibrate_torch(args, names: list[str]) -> None:
    """Zero-vLLM quantization calibration using `Pi05Torch` + `Pi05DroidCodec` (supports asym192 & int8_channel)."""
    import types

    import torch

    from pi05_train import fakequant
    from pi05_train.model import Pi05Torch, assemble, pack_prefix
    from pi05_train.train_distill import letterbox_patches, letterbox_positions
    from pi05_train.train_sampler import encode_student_prefix
    from pi05_vllm import quant_apply as qa
    from pi05_vllm.codec import Pi05DroidCodec, load_hf_config_dict
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.quant_formats import decode, gptq, nvfp4_global_scale, rtn, weighted_error

    t0 = time.time()
    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    config = load_hf_config_dict(args.model)
    for n in names:
        if problems := qa.recipe_formats_ok(qa.RECIPES[n], config):
            raise SystemExit(f"recipe {n}: {problems}")

    model = Pi05Torch(args.model, device=dev, dtype=dtype)
    codec = Pi05DroidCodec(args.model, config)
    reader = qa.CheckpointReader(args.model)

    if args.calib_lossy == "distilled":
        dnote = model.cfg.get("distilled") or {}
        calib_cfg = LossyConfig.parse(dnote.get("levers") or "lossless")
    else:
        calib_cfg = LossyConfig.parse(args.calib_lossy)
    if calib_cfg.weights != "bf16":
        raise SystemExit("--calib-lossy must use bf16 weights")

    trials = tuple(int(x) for x in args.calib_trials.split(",")) if args.calib_trials else None
    obs, kinds = calibration_observations(args.data, args.frames, args.perturbed, args.source, trials)
    prepped: list[tuple[np.ndarray, list[int]]] = []
    for o in obs:
        parsed = codec.observation(o)
        ids = codec.prompt_ids_only(parsed)
        raw_imgs = (
            [parsed.exterior_image, parsed.wrist_image]
            if hasattr(parsed, "exterior_image")
            else [parsed.image, parsed.wrist_image]
        )
        from pi05_vllm.openpi_compat import resize_with_pad

        imgs = np.stack([resize_with_pad(im, int(config.vision_config.image_size),
                                         int(config.vision_config.image_size)) for im in raw_imgs], axis=0)
        prepped.append((imgs, ids))
    print(f"torch engine {time.time() - t0:.1f} s; {len(prepped)} calibration frames "
          f"({kinds.count('clean')} clean), lossy={calib_cfg.label()}", flush=True)

    def noise_for(f: int, s: int) -> torch.Tensor:
        arr = np.random.default_rng((30_000, f, s)).standard_normal(
            (model.horizon, model.action_dim), dtype=np.float32
        )
        return torch.from_numpy(arr).to(dev)

    n_text = config.text_config.num_hidden_layers
    kv_only_layers = calib_cfg.kv_only_layers(n_text)

    def run_prefix(imgs_np: np.ndarray, ids: list[int]):
        imgs_t = torch.from_numpy(imgs_np).unsqueeze(0).to(dev)
        if calib_cfg.patches == "letterbox":
            patches = letterbox_patches(dev)
            tok = model.vision(imgs_t.flatten(0, 1), patches=patches).view(1, -1, model.cfg["text_config"]["hidden_size"])
            ipos = letterbox_positions(imgs_t.shape[1], dev)
            h, pos, valid, _, pos0 = assemble(model, tok, ipos, None, [ids], imgs_t.shape[1])
            kv = model.prefix(h, pos, valid, skip=calib_cfg.skip_layers, kv_only=kv_only_layers)
            return kv, valid, pos0, None
        if calib_cfg.tokens == "all" and calib_cfg.merge_layer is None and calib_cfg.prop == "none":
            h, pos, valid, pos0 = pack_prefix(model, imgs_t, [ids])
            kv = model.prefix(h, pos, valid, skip=calib_cfg.skip_layers, kv_only=kv_only_layers)
            return kv, valid, pos0, None
        return encode_student_prefix(
            model, imgs_t, [ids],
            tokens=calib_cfg.tokens, patches=calib_cfg.patches, merge_vit=calib_cfg.merge_layer,
            prop=calib_cfg.prop, skip=calib_cfg.skip_layers, kv_only=kv_only_layers,
        )

    def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

    check_idx = list(range(0, len(prepped), max(1, len(prepped) // args.check_frames)))[: args.check_frames]
    with torch.inference_mode():
        base = {}
        for f in check_idx:
            kv, valid, pos0, exp_bias = run_prefix(*prepped[f])
            eps = noise_for(f, 0)[None, None]
            base[f] = model.sample(kv, valid, pos0, eps, "euler10", bias=exp_bias)[0, 0].float().cpu().numpy()

    targets: dict[str, tuple[str, bool]] = {}
    for n in names:
        for cls, (_, method) in qa.RECIPES[n]["weights"].items():
            for _, path in qa.target_modules(config, [cls]):
                prev = targets.get(path, (cls, False))
                targets[path] = (cls, prev[1] or method == "gptq")

    hook_to_path: dict[str, str] = {}
    stats: dict[str, Stats] = {}
    for path, (_, need_h) in targets.items():
        hname = _torch_hook_name(path)
        k = model.w[hname + ".weight"].shape[1]
        stats[path] = Stats(k, dev, need_h)
        hook_to_path[hname] = path

    orig_lin = Pi05Torch.lin

    def stats_lin(m_self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
        path = hook_to_path.get(name)
        if path is not None:
            stats[path].add(x)
        return orig_lin(m_self, x, name, bias)

    t1 = time.time()
    model.lin = types.MethodType(stats_lin, model)
    try:
        with torch.inference_mode():
            for f, (imgs_np, ids) in enumerate(prepped):
                kv, valid, pos0, exp_bias = run_prefix(imgs_np, ids)
                eps = torch.stack([noise_for(f, s) for s in range(args.noises)], dim=0)[None]
                model.sample(kv, valid, pos0, eps, "euler10", bias=exp_bias)
                if f % 64 == 63:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    print(f"  calibration frame {f + 1}/{len(prepped)} ({time.time() - t1:.0f} s)", flush=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()
    finally:
        model.__dict__.pop("lin", None)
    print(f"  statistics (torch): {time.time() - t1:.1f} s", flush=True)

    kv_only_paths = {
        f"prefix_lm.layers.{i}.{p}"
        for i in kv_only_layers
        for p in ("mlp.gate_up_proj", "mlp.down_proj", "self_attn.o_proj")
    }
    silent = [path for path, st in stats.items() if st.n == 0 and path not in kv_only_paths]
    if silent:
        raise RuntimeError(f"calibration hooks never fired for {len(silent)} modules, e.g. {silent[:3]}")

    summary = {"recipes": {}, "frames": len(prepped), "calib_lossy": calib_cfg.label(),
               "noises": args.noises, "engine": "torch"}
    written: dict[str, tuple[str, dict, dict]] = {}
    for name in names:
        recipe = qa.RECIPES[name]
        t1 = time.time()
        wkey = json.dumps(recipe["weights"], sort_keys=True)
        first = None
        if wkey in written:
            first, out_tensors, errors = written[wkey]
        else:
            out_tensors, errors = {}, {}
            with torch.inference_mode():
                for cls, (fmt, method) in recipe["weights"].items():
                    for _, path in qa.target_modules(config, [cls]):
                        pname = path + ".weight"
                        w = qa.fused_checkpoint_tensor(reader, pname, torch.float32).to(dev)
                        st = stats[path]
                        entry: dict = {"format": fmt, "method": method, "class": cls}
                        if fmt == "nvfp4":
                            entry["global_scale"] = float(nvfp4_global_scale(w))
                        bias_name = path + ".bias" if _has_checkpoint_bias(reader, path, qa._FUSED) else None
                        if method == "gptq" and st.n > 0:
                            codes, scales = gptq(w, st.hessian(), fmt, block=args.gptq_block, damp=args.damp)
                        else:
                            b = None
                            if bias_name is not None:
                                b = qa.fused_checkpoint_tensor(reader, bias_name, torch.float32).to(dev)
                            mean_in = st.mean() if (b is not None and st.n > 0) else None
                            codes, scales, b_new = rtn(w, fmt, mean_input=mean_in, bias=b)
                            if b_new is not None:
                                entry.update(bias=b_new.to(torch.bfloat16), bias_name=bias_name)
                        q = decode(codes, scales, fmt, torch.float32)
                        if st.H is not None and st.n > 0:
                            h = st.hessian()
                            entry["rel_out_err"] = weighted_error(w, q, h) / max(
                                weighted_error(w, torch.zeros_like(w), h), 1e-30
                            )
                        entry["rel_fro_err"] = float((q - w).norm() / w.norm())
                        out_tensors[pname] = {"codes": codes, "scales": scales, **entry}
                        errors[pname] = {k: v for k, v in entry.items() if k.startswith("rel_")}
            written[wkey] = (name, out_tensors, errors)
        meta = qa.save_artifact(
            name + args.suffix, recipe, args.model, out_tensors,
            same_codes_as=None if first is None else first + args.suffix,
            extra={
                "calibration": {"frames": len(prepped), "skipped": 0, "clean": kinds.count("clean"),
                                "data": args.data, "calib_lossy": calib_cfg.label(), "noises": args.noises,
                                "gptq_block": args.gptq_block, "damp": args.damp, "engine": "torch"},
                "transform_rel_l2_max": 0.0,
            },
        )
        worst = sorted(errors.items(), key=lambda kv: -kv[1].get("rel_out_err", kv[1]["rel_fro_err"]))[:5]
        summary["recipes"][name] = {
            "artifact": name + args.suffix, "digest": meta["digest"], "seconds": time.time() - t1,
            "transform_rel_l2_max": 0.0, "worst_tensors": worst, "codes_of": first,
            "mean_rel_out_err": float(np.mean([e["rel_out_err"] for e in errors.values()
                                               if "rel_out_err" in e] or [np.nan])),
        }
        print(f"  {name}: digest {meta['digest']}, {len(out_tensors)} tensors, {time.time() - t1:.1f} s; "
              f"worst {worst[:2]}", flush=True)

    # Verify each artifact in fake-quantized Pi05Torch numerics vs bf16 reference on check_idx frames.
    with torch.inference_mode():
        for name in names:
            fakequant.install(model, name + args.suffix)
            try:
                diffs = []
                for f in check_idx:
                    kv, valid, pos0, exp_bias = run_prefix(*prepped[f])
                    eps = noise_for(f, 0)[None, None]
                    got = model.sample(kv, valid, pos0, eps, "euler10", bias=exp_bias)[0, 0].float().cpu().numpy()
                    diffs.append(rel_l2(got, base[f]))
            finally:
                fakequant._disable(model)
                model.__dict__.pop("_fq", None)
            summary["recipes"][name]["lane_rel_l2_vs_bf16"] = {
                "mean": float(np.mean(diffs)), "max": float(np.max(diffs))
            }
            print(f"{name}: torch fakequant rel L2 vs bf16 mean {np.mean(diffs):.3e} max {np.max(diffs):.3e}",
                  flush=True)

    reader.close()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {args.out} ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
