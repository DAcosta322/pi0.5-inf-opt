#!/usr/bin/env python
"""Which token reductions does pi0.5-DROID tolerate? CPU study on the dev frames (bench/cpu_ref.py).

The R1 gate showed that dropping the letterbox padding changes the action distribution as much as losing a camera,
and the CPU reference confirmed that this is the model, not the lane. This script compares reductions that keep what
the padding tokens carry. Each variant is "<siglip>/<prefix>":

  siglip   full            every patch
           drop            padding rows 0-2 and 13-15 removed (patches=letterbox)
           pad:K           padding merged into K tokens per camera with log-size attention weights (K in PAD_LAYOUTS)
           padn:K          the same without the weights
           reg:K           K of the 96 padding patches per camera kept as they are, evenly spaced, the rest removed
           froz            padding removed from the queries; its keys/values per layer are constants (calibration mean)
           mid<L>:N        all 256 patches through the first L layers, then ToMe-merged to N per camera (log-size weights)
  prefix   same            the SigLIP output tokens
           drop            SigLIP's padding tokens removed (meaningful with siglip=full | pad:K | reg:K)
           pad:K | padn:K  SigLIP's padding tokens merged into K per camera (siglip=full)
           reg:K           K of them kept (siglip=full)
           froz            removed from the queries; constant keys/values (calibration mean) per layer
  optional "+c2" or "+c2n": content tokens averaged 2x2 (with / without log-size weights);
           "+tome:N": content tokens merged to N in total by bipartite matching on SigLIP features, log-size weights;
           "+all:N": the same over padding and content together (N in total);
           "+lm<L>:N" / "+lmk<L>:N": before prefix layer L, the image tokens merged to N in total, matched on their hidden
           states / on the previous layer's keys. Several may follow each other ("+lm2:256+lm6:128"). The expert then
           reads fewer keys from layer L on, and all of them before it

  optional "@<weights>" last: a quantisation artifact, e.g. "full/same@q1a" or
           "full/same@q2ra:siglip_fc1=fp8_token" (CpuRef.quantized; results key on the whole string)
  optional "~<schedule>" at the very end: the flow sampler (pi05_vllm/sampler.py), e.g. "full/same@q1a~parz2"

  CUDA_VISIBLE_DEVICES= .venv/bin/python bench/token_study.py --variants "drop/same;full/drop;pad:12/same" --frames 48

Every variant uses the same noises as the lossless run. Per frame: relative L2 of the executed actions in robot space,
and the R1 statistics (scripts/dist_gate.per_frame, paired). Results append to results/token_study/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.cpu_ref import CAMS, GRID, IMG_TOKENS, CpuRef, lane_inputs  # noqa: E402

PAD = [r * GRID + c for r in (0, 1, 2, 13, 14, 15) for c in range(GRID)]
CONTENT = [r * GRID + c for r in range(3, 13) for c in range(GRID)]
# tokens per camera -> (patch rows per block within a 3-row band, columns per block)
PAD_LAYOUTS = {2: (3, 16), 4: (3, 8), 6: (1, 16), 8: (3, 4), 12: (1, 8), 16: (3, 2), 24: (1, 4), 48: (1, 2), 96: (1, 1)}


def pad_groups(k: int) -> list[list[int]]:
    br, bc = PAD_LAYOUTS[k]
    out = []
    for band in (0, 13):
        for r in range(band, band + 3, br):
            for c in range(0, GRID, bc):
                out.append([rr * GRID + cc for rr in range(r, r + br) for cc in range(c, c + bc)])
    assert len(out) == k and sorted(sum(out, [])) == PAD
    return out


def pad_registers(k: int) -> list[list[int]]:
    return [[PAD[int(i)]] for i in np.linspace(0, len(PAD) - 1, k)]


class Tok:
    """One token: camera, member patches, and whether it came from padding."""

    def __init__(self, cam, members, pad):
        self.cam, self.members, self.pad = cam, members, pad

    @property
    def pos(self) -> float:
        return 256.0 * self.cam + float(np.mean(self.members))


def siglip_tokens(spec: str) -> tuple[list[Tok], bool]:
    name, _, k = spec.partition(":")
    if name == "full":
        groups, log = [[p] for p in range(GRID * GRID)], False
    elif name in ("drop", "froz"):
        groups, log = [[p] for p in CONTENT], False
    elif name in ("pad", "padn"):
        groups, log = pad_groups(int(k)) + [[p] for p in CONTENT], name == "pad"
    elif name == "reg":
        groups, log = pad_registers(int(k)) + [[p] for p in CONTENT], False
    else:
        raise ValueError(spec)
    groups = sorted(groups, key=min)
    pad = set(PAD)
    return [Tok(c, g, g[0] in pad) for c in range(CAMS) for g in groups], log


def prefix_groups(toks: list[Tok], spec: str) -> tuple[list[list[int]], bool]:
    """Groups of SigLIP token indices forming the prefix's image tokens, before any content merge."""
    name, _, k = spec.partition(":")
    if name == "same":
        return [[i] for i in range(len(toks))], False
    if name in ("drop", "froz"):
        return [[i] for i, t in enumerate(toks) if not t.pad], False
    if not all(len(t.members) == 1 for t in toks if t.pad) or sum(t.pad for t in toks) != CAMS * len(PAD):
        raise ValueError(f"prefix {spec} needs siglip=full")
    index = {(t.cam, t.members[0]): i for i, t in enumerate(toks)}
    keep = pad_groups(int(k)) if name in ("pad", "padn") else pad_registers(int(k))
    groups = [[index[c, p] for p in g] for c in range(CAMS) for g in keep]
    groups += [[i] for i, t in enumerate(toks) if not t.pad]
    return sorted(groups, key=min), name == "pad"


def merge_content_2x2(toks, groups):
    by_cell: dict[tuple, list[int]] = {}
    rest = []
    for g in groups:
        t = toks[g[0]]
        if t.pad or len(g) != 1:
            rest.append(g)
            continue
        r, c = divmod(t.members[0], GRID)
        by_cell.setdefault((t.cam, (r - 3) // 2, c // 2), []).extend(g)
    return sorted(rest + list(by_cell.values()), key=min)


def bipartite(feats: torch.Tensor, groups: list[list[int]], cams: list[int], n_total: int) -> list[list[int]]:
    """Bipartite soft matching (ToMe) on the groups' mean features until n_total groups remain; merges stay within a
    camera."""
    while len(groups) > n_total:
        r = min(len(groups) - n_total, len(groups) // 2)
        x = torch.stack([feats[g].mean(0) for g in groups])
        x = x / x.norm(dim=-1, keepdim=True)
        a, b = list(range(0, len(groups), 2)), list(range(1, len(groups), 2))
        s = x[a] @ x[b].T
        cam = torch.tensor(cams)
        s[cam[a][:, None] != cam[b][None]] = -2
        best, j = s.max(1)
        order = torch.argsort(best, descending=True).tolist()[:r]
        merged, taken = {}, set()
        for i in order:
            merged.setdefault(b[int(j[i])], []).append(a[i])
            taken.add(a[i])
        cams = [c for k, c in enumerate(cams) if k not in taken]
        groups = [g if k not in merged else sum((groups[m] for m in merged[k]), list(g))
                  for k, g in enumerate(groups) if k not in taken]
    return groups


def tome_merge(feats: torch.Tensor, toks, groups, n_total: int, pads_too: bool = False):
    keep = [] if pads_too else [g for g in groups if toks[g[0]].pad]
    rest = [g for g in groups if pads_too or not toks[g[0]].pad]
    return sorted(keep + bipartite(feats, rest, [toks[g[0]].cam for g in rest], n_total), key=min)


def calibrate_frozen(ref: CpuRef, inputs, n: int):
    """Mean per-layer keys/values of the padding tokens over n frames, for siglip=froz and prefix=froz."""
    pad_idx = torch.tensor(PAD)
    vis = [None] * CAMS
    lm = None
    for f in range(n):
        imgs, ids = inputs[f]
        emb = ref.patch_embed(torch.from_numpy(np.stack(imgs)))
        feats = []
        for c in range(CAMS):
            rec: list = []
            feats.append(ref.siglip(emb[c], record=rec))
            rec = [(k[pad_idx], v[pad_idx]) for k, v in rec]
            vis[c] = rec if vis[c] is None else [(k0 + k, v0 + v) for (k0, v0), (k, v) in zip(vis[c], rec)]
        rec = []
        full = torch.cat(feats + [ref.text(ids)])
        ref.prefix(full, torch.arange(len(full)).float(), record=rec)
        sel = torch.cat([pad_idx + c * GRID * GRID for c in range(CAMS)])
        rec = [(k[sel], v[sel]) for k, v in rec]
        lm = rec if lm is None else [(k0 + k, v0 + v) for (k0, v0), (k, v) in zip(lm, rec)]
    pos = torch.cat([pad_idx + c * GRID * GRID for c in range(CAMS)]).float()
    return ([[(k / n, v / n, None) for k, v in cam] for cam in vis], [(k / n, v / n, pos, None) for k, v in lm])


@torch.inference_mode()
def run_variant(ref: CpuRef, spec: str, imgs, ids, noise, full_feats, frozen, schedule: str = "euler10") -> np.ndarray:
    head, *mods = spec.split("+")
    vis_spec, lm_spec = head.split("/")
    mid = re.fullmatch(r"mid(\d+):(\d+)", vis_spec)
    toks, vis_log = siglip_tokens("full" if mid else vis_spec)
    if mid:
        layer, per_cam = int(mid.group(1)), int(mid.group(2))
        emb = ref.patch_embed(torch.from_numpy(np.stack(imgs)))
        pad = set(PAD)
        feats, toks = [], []
        for c in range(CAMS):
            x, gr = ref.siglip(emb[c], merge=(layer, lambda h: sorted(
                bipartite(h, [[i] for i in range(len(h))], [0] * len(h), per_cam), key=min)))
            feats.append(x)
            toks += [Tok(c, g, g[0] in pad) for g in gr]
        feats, vis_log = torch.cat(feats), True
    elif vis_spec == "full":
        feats = full_feats
    else:
        emb = ref.patch_embed(torch.from_numpy(np.stack(imgs)))
        feats = []
        for c in range(CAMS):
            ct = [t for t in toks if t.cam == c]
            x = torch.stack([emb[c, t.members].mean(0) for t in ct])
            w = torch.log(torch.tensor([float(len(t.members)) for t in ct])) if vis_log else None
            feats.append(ref.siglip(x, w, frozen[0][c] if vis_spec == "froz" else None))
        feats = torch.cat(feats)
    groups, lm_log = prefix_groups(toks, lm_spec)
    log = vis_log or lm_log
    later = {}
    for m in mods:
        if mt := re.fullmatch(r"lm(k?)(\d+):(\d+)", m):
            later[int(mt.group(2))] = (bool(mt.group(1)), int(mt.group(3)))
        elif m in ("c2", "c2n"):
            groups = merge_content_2x2(toks, groups)
            log |= m == "c2"
        elif mt := re.fullmatch(r"(tome|all):(\d+)", m):
            groups = tome_merge(feats, toks, groups, int(mt.group(2)), pads_too=mt.group(1) == "all")
            log = True
        else:
            raise ValueError(spec)
    sizes = [[len(toks[i].members) for i in g] for g in groups]
    img = torch.stack([(feats[g] * torch.tensor(s, dtype=torch.float32)[:, None]).sum(0) / sum(s)
                       for g, s in zip(groups, sizes)])
    pos = torch.tensor([sum(toks[i].pos * n for i, n in zip(g, s)) / sum(s) for g, s in zip(groups, sizes)])
    weight = None
    if log:
        weight = torch.cat([torch.log(torch.tensor([float(sum(s)) for s in sizes])), torch.zeros(len(ids))])
    cams = [toks[g[0]].cam for g in groups]  # camera of each image row; updated by every merge inside the prefix

    def merger(by_key: bool, n_total: int):
        def fn(h, k_raw):
            n = len(cams)
            gr = bipartite(k_raw if by_key else h, [[i] for i in range(n)], list(cams), n_total)
            gr = sorted(gr, key=min)
            cams[:] = [cams[g[0]] for g in gr]
            return gr + [[i] for i in range(n, len(h))]

        return fn

    kv = ref.prefix(torch.cat([img, ref.text(ids)]), torch.cat([pos, IMG_TOKENS + torch.arange(len(ids)).float()]), weight,
                    frozen[1] if lm_spec == "froz" else None,
                    merges={layer: merger(*how) for layer, how in later.items()})
    rows = sum(len(k) for k, _, _ in kv) / len(kv) - len(ids)  # mean image tokens per prefix layer
    return ref.sample(kv, len(ids), torch.from_numpy(noise), schedule).numpy(), len(toks), round(rows, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", required=True, help="';'-separated")
    p.add_argument("--name", default="study")
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--data", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--frames", type=int, default=48, help="one frame per dev episode")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--calib", type=int, default=24, help="frames (other episodes) for froz means")
    p.add_argument("--threads", type=int, default=24)
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (CPU only)")
    torch.set_num_threads(args.threads)
    from scripts.dist_gate import H, per_frame, seed_std

    variants = [v for v in args.variants.split(";") if v]
    out_dir = ROOT / "results/token_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = CpuRef(args.model)
    refs = {"": ref}
    for v in variants:
        w = v.partition("~")[0].partition("@")[2]
        if w not in refs:
            refs[w] = ref.quantized(w)
    n_all = len(np.load(args.data)["source"])
    items, prepare, codec = lane_inputs(args.data, n_all, 0, args.model)
    first = {}
    for i, (*_, ep) in enumerate(items):
        first.setdefault(ep, i)
    picks = list(first.values())
    study, calib = picks[: args.frames], picks[args.frames : args.frames + args.calib]
    needs_frozen = any("froz" in v for v in variants)
    frozen = calibrate_frozen(ref, [prepare(items[i][0]) for i in calib], len(calib)) if needs_frozen else None
    base_path = out_dir / f"base_{args.frames}x{args.samples}.npz"
    base = np.load(base_path)["robot"] if base_path.exists() else None
    base_new, cands, dims, t0 = [], {v: [] for v in variants}, {}, time.time()
    for n, i in enumerate(study):
        imgs, ids = prepare(items[i][0])
        noise = np.random.default_rng((777, i)).standard_normal((args.samples, 15, 32), dtype=np.float32)
        with torch.inference_mode():
            feats = ref.image_tokens(imgs)
            if base is None:
                kv = ref.prefix(torch.cat([feats, ref.text(ids)]), torch.arange(IMG_TOKENS + len(ids)).float())
                base_new.append(codec.actions(ref.denoise(kv, len(ids), torch.from_numpy(noise)).numpy()))
        feats_of = {"": feats}
        for v in variants:
            spec, _, schedule = v.partition("~")
            spec, _, w = spec.partition("@")
            if w not in feats_of:
                with torch.inference_mode():
                    feats_of[w] = refs[w].image_tokens(imgs)
            x, nv, nl = run_variant(refs[w], spec, imgs, ids, noise, feats_of[w], frozen, schedule or "euler10")
            cands[v].append(codec.actions(x))
            dims[v] = (nv, nl)
        if n % 8 == 7:
            print(f"frame {n + 1}/{len(study)} ({time.time() - t0:.0f} s)", flush=True)
    if base is None:
        base = np.stack(base_new).astype(np.float32)
        np.savez(base_path, robot=base, frames=np.asarray(study))
    sigma = seed_std(base)
    res = {}
    print(f"{'variant':52s} siglip prefix  relL2(med/p90)  energy(mean/p95)  shift(max dim)  spread")
    for v in variants:
        c = np.stack(cands[v]).astype(np.float32)
        a, b = c[:, :, :H], base[:, :, :H]
        rel = np.sqrt(((a - b) ** 2).sum((1, 2, 3)) / (b**2).sum((1, 2, 3)))
        pf = per_frame(base, c, sigma, paired=True)
        r = {"siglip_tokens": dims[v][0], "prefix_image_tokens": dims[v][1], "rel_l2_median": float(np.median(rel)),
             "rel_l2_p90": float(np.quantile(rel, 0.9)), "energy_mean": float(pf["energy"].mean()),
             "energy_p95": float(np.quantile(pf["energy"], 0.95)),
             "shift_max": float(np.abs(pf["shift"].mean(0)).max()),
             "spread_ratio": float(pf["spread_c"].sum() / pf["spread_r"].sum()), "frames": len(study),
             "samples": args.samples}
        res[v] = r
        print(f"{v:52s} {r['siglip_tokens']:5d} {r['prefix_image_tokens']:6.0f}   {r['rel_l2_median']:.3f}/{r['rel_l2_p90']:.3f}"
              f"     {r['energy_mean']:.3f}/{r['energy_p95']:.3f}        {r['shift_max']:.3f}        {r['spread_ratio']:.3f}",
              flush=True)
    path = out_dir / f"{args.name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **res}, indent=1))
    print(f"-> {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
