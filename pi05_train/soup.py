#!/usr/bin/env python
"""Greedy Tower-Aware Model Soup for π0.5 student checkpoints (zero runtime cost).

Evaluates a list of co-initialized specialist checkpoints (which share an identical coordinate basis) on held-out dev
frames (clean + optional `pi05_vllm/perturb.py` perturbations), starts from the best single checkpoint, and greedily
searches independent convex mixing weights for:
  - Vision tower + multimodal projector (`vision_tower.*`, `multi_modal_projector.*`)
  - Gemma prefix + Action Expert (`prefix_lm.*`, `expert.*`, keeping frozen `embed_tokens` exact)

Accepts every mixture that strictly lowers the dev objective:
    score = e_coef + 0.25 * shift_max + 0.50 * |spread - 1.0|  (+ 0.75 * perturbed_score when --perturb-dev)

Usage:
  python -m pi05_train.soup --teacher checkpoints/pi05_libero_vllm \\
      --candidates checkpoints/libero_fast5x_s1,checkpoints/libero_fast5x_s1_aug,checkpoints/libero_fast5x_s1_mf \\
      --dev data/libero_frames.npz --perturb-dev --out checkpoints/libero_fast5x_soup \\
      --report results/fast5x/libero_soup.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import zlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_train.data import PromptIds, collate, eval_frames  # noqa: E402
from pi05_train.distill import export_checkpoint  # noqa: E402
from pi05_train.model import Pi05Torch, pack_prefix  # noqa: E402
from pi05_train.train_distill import energy_coefficient  # noqa: E402
from pi05_train.train_sampler import encode_student_prefix  # noqa: E402
from pi05_vllm.lossy import LossyConfig  # noqa: E402
from pi05_vllm.openpi_compat import resize_with_pad  # noqa: E402
from pi05_vllm.perturb import CAMERA_KEYS, KINDS, LIBERO_CAMERA_KEYS, perturb_observation  # noqa: E402
from pi05_vllm.samples import client_side, droid_frames, libero_frames  # noqa: E402

VISION_PREFIXES = ("vision_tower.", "multi_modal_projector.")
FROZEN_KEYS = ("prefix_lm.embed_tokens.weight",)


def is_vision_key(k: str) -> bool:
    return k.startswith(VISION_PREFIXES)


def blend_checkpoints(
    ckpts: list[dict[str, torch.Tensor]],
    w_vis: list[float],
    w_body: list[float],
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Compute tower-aware convex weight combination across co-initialized checkpoints."""
    assert len(ckpts) == len(w_vis) == len(w_body) and len(ckpts) >= 1
    out: dict[str, torch.Tensor] = {}
    keys = list(ckpts[0].keys())
    for k in keys:
        if k in FROZEN_KEYS:
            out[k] = ckpts[0][k].to(dtype)
            continue
        ws = w_vis if is_vision_key(k) else w_body
        acc = None
        for ck, alpha in zip(ckpts, ws):
            if alpha == 0.0:
                continue
            term = ck[k].float() * float(alpha)
            acc = term if acc is None else (acc + term)
        assert acc is not None
        out[k] = acc.to(dtype)
    return out


def _perturbed_dev_items(dev_path: str, teacher_dir: str, n_pert: int) -> list:
    if n_pert <= 0:
        return []
    with np.load(dev_path) as z:
        is_libero = "wrist" in z.files and "image" in z.files
    ids_fn = PromptIds(teacher_dir)
    if is_libero:
        base = libero_frames(dev_path)
        keys = LIBERO_CAMERA_KEYS
    else:
        base = droid_frames(dev_path)
        keys = CAMERA_KEYS
    picks = np.linspace(0, len(base) - 1, min(n_pert, len(base))).round().astype(int)
    items = []
    for j, i in enumerate(picks):
        kind = KINDS[j % len(KINDS)]
        obs = perturb_observation(base[i], kind, zlib.crc32(f"soup:{kind}:{i}".encode()), keys)
        if not is_libero:
            obs = client_side(obs)
            imgs = np.stack([
                resize_with_pad(np.asarray(obs["observation/exterior_image_1_left"])),
                resize_with_pad(np.asarray(obs["observation/wrist_image_left"])),
            ])
            state = np.concatenate([
                np.asarray(obs["observation/joint_position"], np.float64),
                np.asarray(obs["observation/gripper_position"], np.float64).reshape(-1),
            ])
        else:
            imgs = np.stack([
                resize_with_pad(np.asarray(obs["observation/image"])),
                resize_with_pad(np.asarray(obs["observation/wrist_image"])),
            ])
            state = np.asarray(obs["observation/state"], np.float64)
        items.append((imgs, ids_fn(str(obs["prompt"]), state), {"kind": kind, "n": j}))
    return items


def _eval_score(metrics: dict[str, float]) -> float:
    return float(metrics["e_coef"] + 0.25 * metrics["shift_max"] + 0.50 * abs(metrics["spread"] - 1.0))


@torch.no_grad()
def eval_student_on_items(
    model: Pi05Torch,
    items: list,
    ref_memo: dict[int, torch.Tensor],
    *,
    robot: int,
    samples: int,
    batch: int,
    schedule: str,
    tokens: str,
    patches: str,
    merge_vit: int | None,
    prop: str,
    skip: int,
    kv_only: frozenset[int] = frozenset(),
    seed: int = 4321,
) -> dict[str, float]:
    gen = torch.Generator(device=model.device).manual_seed(seed)
    acc: dict[str, list[torch.Tensor]] = {"mse": [], "mean_s": [], "mean_t": [], "var_s": [], "var_t": [], "o8": [], "t8": []}
    for i in range(0, len(items), batch):
        sub = items[i : i + batch]
        imgs, ids, _ = collate(sub)
        imgs = imgs.to(model.device)
        eps = torch.randn(len(sub), samples, model.horizon, model.action_dim, device=model.device, generator=gen)
        target = ref_memo[i]
        kv, valid, pos0, exp_bias = encode_student_prefix(
            model, imgs, ids, tokens=tokens, patches=patches, merge_vit=merge_vit, prop=prop,
            skip=skip, kv_only=kv_only,
        )
        out = model.sample(kv, valid, pos0, eps, schedule, bias=exp_bias)
        o8, t8 = out[:, :, :8, :robot].float(), target[:, :, :8, :robot].float()
        acc["mse"].append((o8 - t8).pow(2).mean(dim=(1, 2, 3)).cpu())
        acc["mean_s"].append(o8.mean(1).cpu())
        acc["mean_t"].append(t8.mean(1).cpu())
        acc["var_s"].append(o8.var(1).cpu())
        acc["var_t"].append(t8.var(1).cpu())
        acc["o8"].append(o8.cpu())
        acc["t8"].append(t8.cpu())
    cat = {k: torch.cat(v) for k, v in acc.items()}
    sd_t = cat["var_t"].mean(dim=(0, 1)).sqrt().clamp(min=1e-6)
    shift = ((cat["mean_s"] - cat["mean_t"]).mean(dim=(0, 1)) / sd_t).abs()
    ratio = cat["var_s"].mean(dim=(0, 1)).sqrt() / sd_t
    coef = energy_coefficient(cat["o8"], cat["t8"])
    m = {
        "mse": float(cat["mse"].mean()),
        "spread": float(ratio.mean()),
        "shift_max": float(shift.max()),
        "e_coef": float(coef.mean()),
        "e_coef_p95": float(coef.quantile(0.95)),
    }
    m["score"] = _eval_score(m)
    return m


@torch.no_grad()
def _build_ref_memo(
    teacher: Pi05Torch, items: list, *, samples: int, batch: int, seed: int = 4321
) -> dict[int, torch.Tensor]:
    gen = torch.Generator(device=teacher.device).manual_seed(seed)
    memo: dict[int, torch.Tensor] = {}
    for i in range(0, len(items), batch):
        sub = items[i : i + batch]
        imgs, ids, _ = collate(sub)
        imgs = imgs.to(teacher.device)
        eps = torch.randn(len(sub), samples, teacher.horizon, teacher.action_dim, device=teacher.device, generator=gen)
        h, pos, valid, pos0 = pack_prefix(teacher, imgs, ids)
        memo[i] = teacher.sample(teacher.prefix(h, pos, valid), valid, pos0, eps, "euler10")
    return memo


def greedy_tower_soup(
    ckpts: list[dict[str, torch.Tensor]],
    eval_fn,
    *,
    alphas: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50),
) -> tuple[list[float], list[float], dict]:
    """Greedy tower-aware model soup over `ckpts` given `eval_fn(w_vis, w_body) -> dict` with `'combined_score'`."""
    n = len(ckpts)
    indiv = []
    for i in range(n):
        wv = [1.0 if j == i else 0.0 for j in range(n)]
        wb = list(wv)
        res = eval_fn(wv, wb)
        indiv.append((res["combined_score"], i, res))
    indiv.sort(key=lambda x: x[0])
    best_score, best_idx, best_res = indiv[0]
    w_vis = [1.0 if j == best_idx else 0.0 for j in range(n)]
    w_body = list(w_vis)
    history = [{"step": "init", "candidate": best_idx, "w_vis": list(w_vis), "w_body": list(w_body), **best_res}]

    for _, cand_idx, _ in indiv[1:]:
        # Coordinate 1: blend vision tower
        best_a_vis = 0.0
        for a in alphas:
            wv_try = [(1.0 - a) * w + (a if j == cand_idx else 0.0) for j, w in enumerate(w_vis)]
            res = eval_fn(wv_try, w_body)
            if res["combined_score"] < best_score - 1e-6:
                best_score, best_res, best_a_vis = res["combined_score"], res, a
        if best_a_vis > 0.0:
            w_vis = [(1.0 - best_a_vis) * w + (best_a_vis if j == cand_idx else 0.0) for j, w in enumerate(w_vis)]
            history.append({
                "step": f"vis+{cand_idx}@{best_a_vis:.2f}",
                "w_vis": [round(x, 4) for x in w_vis],
                "w_body": [round(x, 4) for x in w_body],
                **best_res,
            })

        # Coordinate 2: blend Gemma prefix + Action Expert
        best_a_body = 0.0
        for a in alphas:
            wb_try = [(1.0 - a) * w + (a if j == cand_idx else 0.0) for j, w in enumerate(w_body)]
            res = eval_fn(w_vis, wb_try)
            if res["combined_score"] < best_score - 1e-6:
                best_score, best_res, best_a_body = res["combined_score"], res, a
        if best_a_body > 0.0:
            w_body = [(1.0 - best_a_body) * w + (best_a_body if j == cand_idx else 0.0) for j, w in enumerate(w_body)]
            history.append({
                "step": f"body+{cand_idx}@{best_a_body:.2f}",
                "w_vis": [round(x, 4) for x in w_vis],
                "w_body": [round(x, 4) for x in w_body],
                **best_res,
            })

    return w_vis, w_body, {
        "individual": [{"idx": i, **r} for _, i, r in indiv],
        "selected": {"w_vis": [round(x, 4) for x in w_vis], "w_body": [round(x, 4) for x in w_body], **best_res},
        "history": history,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", required=True, help="lossless teacher checkpoint for dev evaluation")
    p.add_argument("--candidates", required=True, help="comma-separated list of co-initialized student checkpoints")
    p.add_argument("--dev", required=True, help="dev frames npz (data/libero_frames.npz or data/droid101_dev.npz)")
    p.add_argument("--eval-frames", type=int, default=64)
    p.add_argument("--perturb-dev", action="store_true", help="include perturbed dev frames in soup scoring")
    p.add_argument("--pert-frames", type=int, default=48)
    p.add_argument("--eval-samples", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--schedule", default="euler10", help="sampler schedule for soup evaluation (euler10 or euler1)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--out", required=True, help="output checkpoint directory for the souped model")
    p.add_argument("--report", default=None, help="optional JSON report path")
    args = p.parse_args()

    t0 = time.time()
    cand_dirs = [c.strip() for c in args.candidates.split(",") if c.strip()]
    if len(cand_dirs) < 2:
        raise SystemExit("--candidates requires at least 2 checkpoint directories")
    dtype = getattr(torch, args.dtype)
    dev = torch.device(args.device)

    dev_set = eval_frames(args.dev, args.teacher, args.eval_frames)
    clean_items = [dev_set[i] for i in range(len(dev_set))]
    pert_items = _perturbed_dev_items(args.dev, args.teacher, args.pert_frames) if args.perturb_dev else []

    teacher = Pi05Torch(args.teacher, device=dev, dtype=dtype)
    robot = int(teacher.cfg.get("robot_action_dim", 8))
    clean_memo = _build_ref_memo(teacher, clean_items, samples=args.eval_samples, batch=args.batch, seed=4321)
    pert_memo = (
        _build_ref_memo(teacher, pert_items, samples=args.eval_samples, batch=args.batch, seed=9876)
        if pert_items
        else {}
    )
    del teacher
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    ckpts_cpu: list[dict[str, torch.Tensor]] = []
    base_cfg = None
    for d in cand_dirs:
        m = Pi05Torch(d, device="cpu", dtype=dtype)
        if base_cfg is None:
            base_cfg = m.cfg
        else:
            if set(m.w.keys()) != set(ckpts_cpu[0].keys()):
                raise SystemExit(f"candidate {d} has different weight keys from {cand_dirs[0]}")
        ckpts_cpu.append(m.w)

    assert base_cfg is not None
    dnote = base_cfg.get("distilled") or {}
    tokens = str(dnote.get("tokens", "all"))
    patches = str(dnote.get("patches", "all"))
    merge_vit = dnote.get("merge_vit")
    prop = str(dnote.get("prop", "none"))
    skip = int(dnote.get("skip", 0))
    kv_only_str = str(dnote.get("kv_only") or "none")
    kv_only_set = (
        frozenset()
        if kv_only_str == "none"
        else LossyConfig.parse(f"depth=kv:{kv_only_str}").kv_only_layers(int(base_cfg["text_config"]["num_hidden_layers"]))
    )

    student = Pi05Torch(cand_dirs[0], device=dev, dtype=dtype, weights={k: v.to(dev) for k, v in ckpts_cpu[0].items()}, cfg=base_cfg)

    def eval_mix(wv: list[float], wb: list[float]) -> dict:
        blended = blend_checkpoints(ckpts_cpu, wv, wb, dtype=dtype)
        for k, v in blended.items():
            student.w[k] = v.to(dev, non_blocking=True)
        student._cond_cache = {}
        mc = eval_student_on_items(
            student, clean_items, clean_memo, robot=robot, samples=args.eval_samples, batch=args.batch,
            schedule=args.schedule, tokens=tokens, patches=patches, merge_vit=merge_vit, prop=prop,
            skip=skip, kv_only=kv_only_set, seed=4321,
        )
        out = {"clean": mc, "combined_score": mc["score"]}
        if pert_items:
            mp = eval_student_on_items(
                student, pert_items, pert_memo, robot=robot, samples=args.eval_samples, batch=args.batch,
                schedule=args.schedule, tokens=tokens, patches=patches, merge_vit=merge_vit, prop=prop,
                skip=skip, kv_only=kv_only_set, seed=9876,
            )
            out["perturbed"] = mp
            out["combined_score"] = float(mc["score"] + 0.75 * mp["score"])
        return out

    w_vis, w_body, report = greedy_tower_soup(ckpts_cpu, eval_mix)
    final_w = blend_checkpoints(ckpts_cpu, w_vis, w_body, dtype=dtype)
    note = dict(dnote)
    note["soup"] = {
        "candidates": cand_dirs,
        "w_vis": [round(x, 4) for x in w_vis],
        "w_body": [round(x, 4) for x in w_body],
        "combined_score": round(float(report["selected"]["combined_score"]), 5),
    }
    export_checkpoint(cand_dirs[0], final_w, base_cfg, args.out, note)
    report["candidates"] = cand_dirs
    report["out"] = args.out
    report["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(report["selected"], indent=2), flush=True)
    if args.report:
        rp = pathlib.Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Exported souped checkpoint to {args.out} in {report['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
