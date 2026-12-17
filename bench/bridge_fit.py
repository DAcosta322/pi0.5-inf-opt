#!/usr/bin/env python
"""Why BridgeNet corrects so little of Gemma's K/V (b2: 97% of the change left over), 2026-12-16. The network alone, trained on the
newest frame's true K/V with no action loss; every variant sees the same batches and targets, so they compare directly.

  same64    b2's network on 64 fixed pairs only: can it fit at all (a bug or too small a network shows here)
  b2        b2's network, SigLIP's first 8 layers frozen
  b2_fast   the same with that SigLIP copy trained too, as b2 did
  vit26     the features after 26 of the 27 SigLIP layers: what the cut at layer 8 costs
  vit26_d12 the same with 12 blocks instead of 4
  vit26_512 the same with 4 blocks on all 512 patches instead of 128 2x2 cells
  h12       Gemma's true input of layer 12 on both frames: nearly the answer, so it must get close to 0 (checks the pipeline)

--aug P: a share P of the newest training images is changed (exposure, contrast, shift, a covered patch) while the earlier frame is
not, with targets computed for the changed image: many more and larger changes than neighbouring frames have.

Reported on dev frames, clean and with R1's perturbations on the newest frame only ("news"): the share of the K/V change left over,
also by quartile of the change's size; how much of the change a one-level pixel noise causes; and the energy of the original
expert's actions (10 steps, read late) with each variant's K/V, with none, with the exact ones, and with the exact change scaled
down to the same error.
  python bench/bridge_fit.py --minutes 35 --out results/bridge_fit.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi05_train.bridge import CELLS, Bridge, BridgeConfig, BridgeNet, cells, uncells  # noqa: E402

NI, K0 = 512, 12


class PatchNet(BridgeNet):
    """BridgeNet on single patches: 512 tokens instead of 128."""

    def __init__(self, cfg: BridgeConfig):
        super().__init__(cfg)
        d = cfg.width
        self.in_new, self.in_diff = nn.Linear(cfg.vit_dim, d), nn.Linear(cfg.vit_dim, d, bias=False)
        self.pos = nn.Parameter(torch.randn(cfg.cams * 4 * CELLS * CELLS, d) * 0.02)
        self.out_kv = nn.Linear(d, (cfg.layers - cfg.kv_from) * 512)
        nn.init.zeros_(self.out_kv.weight)
        nn.init.zeros_(self.out_kv.bias)

    def forward(self, f_new, f_old, stale_tok, s_new, s_old, s_pred=None):
        c = self.cfg
        a, b = F.layer_norm(f_new, (c.vit_dim,)), F.layer_norm(f_old, (c.vit_dim,))
        st = uncells(stale_tok.repeat(1, 1, 4), c.cams)  # a cell's token for each of its patches
        s = self.in_state(torch.cat([s_new, 16.0 * (s_new - s_old), 16.0 * (s_new - s_pred)], dim=-1))[:, None]
        x = self.in_new(a) + self.in_diff(4.0 * (a - b)) + st + self.pos + s
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        y = self.out_kv(x)
        y = y.view(*y.shape[:2], c.layers - c.kv_from, 2, 256).permute(2, 3, 0, 1, 4)
        y = y * self.kv_unit[:, :, None, None, None].to(y.dtype)
        return y[:, 0], y[:, 1], self.out_cond(x.mean(1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--train", default="data/droid_train,data/droid_train2")
    p.add_argument("--dev", default=str(ROOT / "data/droid101_dev.npz"))
    p.add_argument("--variants", default="b2,b2_fast,vit26,vit26_d12,vit26_512,h12")
    p.add_argument("--minutes", type=float, default=35)
    p.add_argument("--fixed-steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-fast", type=float, default=5e-5)
    p.add_argument("--aug", type=float, default=0.0)
    p.add_argument("--clean", type=int, default=128)
    p.add_argument("--per-kind", type=int, default=16)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--out", default=str(ROOT / "results/bridge_fit.json"))
    args = p.parse_args()
    from pi05_train.model import Pi05Torch, pack_prefix
    from pi05_train.train_bridge import Pairs, augment, collate, eval_pairs, to_device
    from pi05_train.train_distill import energy_coefficient

    torch.manual_seed(0)
    res: dict = {"args": vars(args), "curve": []}
    out_path = pathlib.Path(args.out)

    def save() -> None:
        out_path.write_text(json.dumps(res, indent=1))

    m = Pi05Torch(args.model, device="cuda", dtype=torch.bfloat16)
    # the tensors every variant needs, taken from the prefix's own pass: SigLIP layer inputs and Gemma's input of layer 12
    tap: dict = {}
    vision, prefix = m.vision, m.prefix

    def vision_tap(x, patches=None, **k):
        rec: list = []
        y = vision(x, patches, record=rec, **k)
        tap["vit8"], tap["vit26"] = (rec[i].reshape(-1, NI, 1152) for i in (8, 26))
        return y

    def prefix_tap(h, pos, valid, *a, record=None, **k):
        rec = {**(record or {}), K0: None}
        y = prefix(h, pos, valid, *a, record=rec, **k)
        tap["h12"] = rec[K0][:, :NI]
        for i in record or {}:
            record[i] = rec[i]
        return y

    m.vision, m.prefix = vision_tap, prefix_tap
    base = dict(layers=m.L, expert_dim=m.width, state_token=False, passes=2, predict=True, kv_from=K0)
    spec = {"b2": ("vit8", {}), "b2_fast": ("fast", {}), "vit26": ("vit26", {}), "vit26_d12": ("vit26", {"depth": 12}),
            "vit26_512": ("vit26", {}), "h12": ("h12", {"vit_dim": 2048}), "same64": ("vit8", {})}

    def make(name: str):
        feat, over = spec[name]
        br = Bridge(m, BridgeConfig(**{**base, **over}, vit_layers=8 if feat == "fast" else 1), seed=0)
        if name.endswith("_512"):
            torch.manual_seed(0)
            br.net = PatchNet(br.cfg).to("cuda")
        br.feat = feat
        return br

    def prepare(br, b):
        old = br.prepare(b["old"], b["ids"])
        old["f"] = dict(tap)
        new = br.prepare(b["new"], b["ids"])
        new["f"] = dict(tap)
        return old, new

    def run(br, b, old, new):
        f = None if br.feat == "fast" else torch.cat([new["f"][br.feat], old["f"][br.feat]])
        return br.correct(old, b["new"], b["old"], b["s_new"], b["s_old"], b["s_pred"], f=f)

    ref_br = make("b2")
    pairs = Pairs([d for d in args.train.split(",") if d], args.model, True)
    usable = pairs.usable(range(len(pairs)))
    pick = torch.linspace(0, len(usable) - 1, 32).round().long().tolist()
    ref_br.calibrate([prepare(ref_br, to_device(collate([pairs[usable[i]]]), "cuda")) for i in pick])
    unit = ref_br.net.kv_unit.clone()
    print(f"{len(usable)} training pairs; unit {[[round(float(y), 3) for y in x] for x in unit]}", flush=True)

    class Trainer:
        def __init__(self, name: str):
            self.name, self.br = name, make(name)
            self.br.net.kv_unit.copy_(unit)
            g = [{"params": list(self.br.net.parameters()), "lr": args.lr}]
            if self.br.feat == "fast":
                g.append({"params": list(self.br.fast.values()), "lr": args.lr_fast})
            self.params = [x for y in g for x in y["params"]]
            self.opt = torch.optim.AdamW(g, weight_decay=0.0, betas=(0.9, 0.95))
            self.lr0 = [y["lr"] for y in g]

        def step(self, b, old, new, factor: float) -> float:
            for g, lr in zip(self.opt.param_groups, self.lr0):
                g["lr"] = lr * factor
            loss = self.br.unexplained(run(self.br, b, old, new)[0], old, new).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()
            return float(loss.detach())

    # 1. b2's network on 64 fixed pairs
    t = Trainer("same64")
    fixed = []
    for i in range(0, 64, 16):
        b = to_device(collate([pairs[usable[(i + j) * (len(usable) // 64)]] for j in range(16)]), "cuda")
        fixed.append((b, *prepare(t.br, b)))
    hist = []
    for s in range(args.fixed_steps):
        loss = t.step(*fixed[s % 4], min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / args.fixed_steps)))
        if s % 100 < 4:
            hist.append(loss)
    res["same64"] = [round(sum(hist[i: i + 4]) / 4, 4) for i in range(0, len(hist), 4)]
    with torch.no_grad():
        res["same64_end"] = sum(float(t.br.unexplained(run(t.br, *f)[0], f[1], f[2]).mean()) for f in fixed) / 4
    print("same64", res["same64"], "end", round(res["same64_end"], 4), flush=True)
    save()
    del t, fixed
    torch.cuda.empty_cache()

    # 2. the variants on the training set
    items = eval_pairs(args.dev, args.model, args.clean, args.per_kind, perturb_old=False, predict=True)
    nets = [Trainer(n) for n in args.variants.split(",") if n]

    @torch.no_grad()
    def evaluate(final: bool) -> dict:
        err = {n.name: [] for n in nets}
        size, jitter, kinds, acts = [], [], [], {}
        g_noise = torch.Generator(device="cuda").manual_seed(4321)
        g_pix = torch.Generator(device="cuda").manual_seed(5)
        for i in range(0, len(items), 8):
            part = items[i: i + 8]
            b = to_device(collate(part), "cuda")
            kinds += [it["kind"] for it in part]
            old, new = prepare(ref_br, b)

            def dist(x, y):  # per frame, mean over layers and K, V of the squared distance in units of kv_unit
                d = [torch.stack([(q[:, :NI].float() - r[:, :NI].float()).pow(2).mean((1, 2)) / unit[j, k] ** 2
                                  for k, (q, r) in enumerate(zip(u, v))]) for j, (u, v) in enumerate(zip(x[K0:], y[K0:]))]
                return torch.stack(d).mean((0, 1)).cpu()

            size.append(dist(old["kv"], new["kv"]))
            kvs = {}
            for n in nets:
                kvs[n.name] = run(n.br, b, old, new)[0]
                err[n.name].append(dist(kvs[n.name], new["kv"]))
            if not final:
                continue
            pix = (b["new"].float() + torch.randint(-1, 2, b["new"].shape, device="cuda", generator=g_pix)).clamp(0, 255)
            pix = torch.where(b["new"].amax(dim=(3, 4), keepdim=True) == 0, 0 * pix, pix).to(torch.uint8)
            jitter.append(dist(ref_br.prepare(pix, b["ids"])["kv"], new["kv"]))
            h, pos, valid, pos0 = pack_prefix(m, b["new"], b["ids_new"])
            eps = torch.randn(len(part), args.samples, m.horizon, m.action_dim, device="cuda", generator=g_noise)
            acts.setdefault("ref", []).append(m.sample(prefix(h, pos, valid), valid, pos0, eps, "euler10")[:, :, :8, :8].float().cpu())

            def blend(a):  # the exact change of the corrected layers, scaled per frame
                a = a.to("cuda")[:, None, None]
                return old["kv"][:K0] + [tuple(torch.cat([(q[:, :NI] + a * (r[:, :NI].float() - q[:, :NI].float())).to(q.dtype),
                                                          q[:, NI:]], 1) for q, r in zip(u, v)) for u, v in zip(old["kv"][K0:], new["kv"][K0:])]

            one = torch.ones(len(part))
            arms = {"none": old["kv"], "exact": blend(one), **kvs}
            for n in nets:  # the exact change scaled so that its error is this network's
                arms[f"{n.name}: scaled exact"] = blend(1 - (err[n.name][-1] / size[-1]).clamp(0, 1).sqrt())
            for name, kv in arms.items():
                x = m.sample(kv, old["valid"], old["pos0"], torch.roll(eps, 1, dims=2), "euler10")[:, :, 1:9, :8]
                acts.setdefault(name, []).append(x.float().cpu())
        size, clean = torch.cat(size), torch.tensor([k == "clean" for k in kinds])
        rec = {}
        for part, sel in (("clean", clean), ("news", ~clean)):
            q = torch.bucketize(size[sel], size[sel].quantile(torch.tensor([0.25, 0.5, 0.75])))
            rec[part] = {n: {"left": float((e := torch.cat(v)[sel]).sum() / size[sel].sum()), "left_median": float((e / size[sel]).median()),
                             "left_by_size": [float(e[q == k].sum() / size[sel][q == k].sum()) for k in range(4)]} for n, v in err.items()}
            if final:
                rec[part]["size_quartiles"] = [float(size[sel][q == k].mean()) for k in range(4)]
                jit = torch.cat(jitter)[sel]
                rec[part]["pixel_noise_share"] = {"median": float((jit / size[sel]).median()),
                                                  "by_size": [float(jit[q == k].sum() / size[sel][q == k].sum()) for k in range(4)]}
                ref = torch.cat(acts["ref"])[sel]
                rec[part]["energy"] = {}
                for name, xs in acts.items():
                    if name != "ref":
                        e = energy_coefficient(torch.cat(xs)[sel], ref)
                        rec[part]["energy"][name] = {"mean": float(e.mean()), "median": float(e.median()), "p95": float(e.quantile(0.95))}
        return rec

    gen = torch.Generator(device="cuda").manual_seed(1)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(pairs, usable), batch_size=args.batch, shuffle=True,
                                         num_workers=args.workers, collate_fn=collate, drop_last=True, persistent_workers=True,
                                         prefetch_factor=4)
    t0, step, done, next_eval = time.time(), 0, False, 5.0
    while not done:
        for b in loader:
            b = to_device(b, "cuda")
            if args.aug:
                b["new"], _ = augment(b["new"], args.aug, gen)
            old, new = prepare(ref_br, b)
            mins = (time.time() - t0) / 60
            f = min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, mins / args.minutes)))
            losses = {n.name: round(n.step(b, old, new, f), 4) for n in nets}
            step += 1
            if step % 50 == 0:
                print(json.dumps({"step": step, "min": round(mins, 1), **losses}), flush=True)
            done = mins >= args.minutes
            if done or mins >= next_eval:
                next_eval += 5.0
                rec = evaluate(done)
                res["curve"].append({"step": step, "min": round(mins, 1), **rec})
                save()
                print(json.dumps({"eval": step, **{k: {n: round(v["left"], 4) for n, v in r.items() if "left" in v}
                                                   for k, r in rec.items()}}), flush=True)
            if done:
                break
    last = res["curve"][-1]
    for part in ("clean", "news"):
        r = last[part]
        print(f"\n[{part}] change size by quartile {[round(x, 2) for x in r['size_quartiles']]}; share caused by +-1 pixel noise: "
              f"median {r['pixel_noise_share']['median']:.3f}, by quartile {[round(x, 3) for x in r['pixel_noise_share']['by_size']]}")
        print(f"{'variant':28s} left   median by size quartile")
        for n, v in r.items():
            if "left" in v:
                print(f"{n:28s} {v['left']:.3f}  {v['left_median']:.3f}  {[round(x, 3) for x in v['left_by_size']]}")
        print(f"{'actions with':28s} energy mean  median  p95")
        for n, v in r["energy"].items():
            print(f"{n:28s} {v['mean']:.4f}       {v['median']:.4f}  {v['p95']:.4f}")


if __name__ == "__main__":
    main()
