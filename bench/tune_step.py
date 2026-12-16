#!/usr/bin/env python
"""Tune the expert step's kernels inside the real denoise graph.

For each --specs entry (name:LossyConfig spec) the fast lane is built and called once on a DROID frame. Every candidate
is measured by capturing the denoise graph again and timing its replays with CUDA events (median of --reps blocks of
--iters replays). Coordinate descent:
  1. split-K GEMMs at their default tiles; the attention: every attn_configs() candidate, with and without PRELOAD
     (first spec only; later specs start from its winner);
  2. each GEMM of the step in turn (qkv, o, gate_up, down, keyed by N, K, WFMT, GELU_MUL; keys tuned for an earlier spec
     are kept): every splitk_configs() candidate, the other GEMMs at their best so far;
  3. the --attn-top best attention candidates of step 1 again, with the tuned GEMMs.
With --base and --attn-variants N, the attention sweep is replaced by the N best configs of the base file's last sweep,
each with and without PRELOAD of 1-3 key blocks, BALANCED splits and the cooperative combine (COOP).
A spec with a parallel-in-time schedule and PI05_SPLITK_ROWS=1 also tunes its passes: each GEMM's row tiles (coarse
sweep, then K tiles, warps and stages around the best; keys kept from --base are skipped), then the passes' attention
tiling. Winners: "rows" {"N,K,WFMT,GELU": [block_m, *cfg]} and "nodes_attn" [cfg].
A candidate counts only if two replays give the same actions (every split reduction is deterministic) and the actions
stay within --max-drift (relative L2) of the production kernels' actions on the same inputs. The production kernels
(no split-K, the default attention) are timed first and, alternating with the winner, at the end.

Writes --out: per spec every measurement, and the winners as {"splitk": {"N,K,WFMT,GELU": cfg}, "attn": {"config": cfg,
"preload": bool, "pre_blocks": int, "balanced": bool, "coop": bool}} (the attention of the first spec), which
PI05_SPLITK=1 PI05_TUNED_STEP=<file> loads.

  scripts/gpu_submit.sh --time 02:00:00 --name tune bash bench/tune_job.sh
"""

from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench._phase0_common import ROOT, Results  # noqa: E402

ROLES = ("qkv", "o", "gate_up", "down")
# The passes' attention tiles that fit in 99 KB of shared memory (bench/parallel_denoise.py ATTN_SWEEP, job 1347).
NODES_ATTN_SWEEP = ((32, 32, 4, 4, 3), (32, 32, 2, 4, 3), (32, 32, 8, 4, 3), (32, 32, 4, 4, 2), (32, 32, 4, 8, 3),
                    (32, 64, 4, 4, 2), (16, 32, 4, 4, 3), (16, 32, 8, 4, 3), (16, 32, 2, 4, 3), (16, 64, 4, 4, 2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--specs", required=True, help="';'-separated name:LossyConfig specs; the first one tunes attention")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-drift", type=float, default=0.03)
    p.add_argument("--attn-top", type=int, default=12)
    p.add_argument("--final-reps", type=int, default=5, help="alternating production/tuned measurements at the end")
    p.add_argument("--out", default=str(ROOT / "results/tuned_step.json"))
    p.add_argument("--base", default=None, help="an earlier --out: start from its winners (attention and GEMM keys) "
                                                 "and sweep only GEMM keys it lacks")
    p.add_argument("--attn-variants", type=int, default=0,
                   help="with --base: sweep the kernel variants of its N best attention configs")
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.pop("PI05_TUNED_STEP", None)  # start from the code's defaults

    import torch

    from pi05_vllm.engine import make_llm
    from pi05_vllm.expert import _wshape
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops.expert_attn import (DEFAULT_ATTN_CONFIG, AttnConfig, NodesAttnConfig, TritonExpertAttention,
                                           attn_configs)
    from pi05_vllm.sampler import ParallelSchedule
    from pi05_vllm.samples import client_side, droid_frames

    res = Results(args.out)
    t0 = time.time()
    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    obs = client_side(droid_frames()[0])
    lossless = Pi05FastPath.from_llm(llm)
    imgs, ids = FastDroidPolicy(lossless, codec).prepare(obs)
    expert = lossless.expert
    attn = expert.attn
    assert isinstance(attn, TritonExpertAttention), "PI05_EXPERT_ATTN=fa2 is set: nothing to tune"
    assert expert.skinny, "PI05_SKINNY_GEMM=0 is set: the split-K kernels are not used"
    res.put(["setup"], {"engine_load_s": round(time.time() - t0, 1), "device": torch.cuda.get_device_name(),
                        "iters": args.iters, "reps": args.reps, "pdl": expert.pdl})
    winners: dict = {"splitk": {}, "attn": None, "rows": {}, "nodes_attn": None}
    if args.base:
        import json

        base = json.loads(pathlib.Path(args.base).read_text())
        winners = {"splitk": dict(base.get("splitk", {})), "attn": base.get("attn"), "rows": dict(base.get("rows", {})),
                   "nodes_attn": base.get("nodes_attn")}
        for key, (bm, *cfg) in winners["rows"].items():
            n, k, wfmt, gelu = (int(v) for v in key.split(","))
            sg.TUNED_ROWS_SPLITK[(n, k, wfmt, bool(gelu))] = (int(bm), sg.SkinnyConfig(*cfg))
        for key, cfg in winners["splitk"].items():
            n, k, wfmt, gelu = (int(v) for v in key.split(","))
            sg.TUNED_SPLITK[(n, k, wfmt, bool(gelu))] = sg.SkinnyConfig(*cfg)
        res.put(["base"], {"file": args.base, "splitk": winners["splitk"], "attn": winners["attn"]})

    plain = {"pre_blocks": 1, "balanced": False, "coop": False}
    rope_on, rows_on = expert.splitk_rope, expert.splitk_rows  # from PI05_SPLITK_ROPE / PI05_SPLITK_ROWS

    def set_state(splitk: bool, attn_cfg: AttnConfig, preload: bool, opts: dict | None = None) -> None:
        expert.splitk = splitk
        expert.splitk_rope = splitk and rope_on  # production: no split-K kernel anywhere
        expert.splitk_rows = splitk and rows_on
        if attn.config != attn_cfg:
            attn.set_config(attn_cfg)
        attn.set_options(preload=preload, **(opts or plain))

    def attn_entry(best) -> dict:
        return {"config": list(best[0]), "preload": bool(best[1]), **(best[2] if len(best) > 2 else plain)}

    def variant_cands(top: list) -> list:
        """(config, preload, opts) for every variant of the given configs; COOP only where head_dim % splits allows."""
        out = []
        for c in top:
            for pre, nb in [(False, 1), (True, 1), (True, 2), (True, 3)]:
                for bal in (False, True):
                    for coop in ((False, True) if attn.coop_ok(c) else (False,)):
                        out.append((c, pre, {"pre_blocks": nb, "balanced": bal, "coop": coop}))
        return out

    for n_spec, item in enumerate([s for s in args.specs.split(";") if s]):
        name, spec = item.split(":", 1)
        cfg = LossyConfig.parse(spec)
        lane = lossless if cfg.lossless else Pi05FastPath.from_llm(llm, lossy=cfg)
        set_state(False, DEFAULT_ATTN_CONFIG, False)
        lane.capture(len(ids))
        lane.infer(imgs, ids)  # prefix K/V and staging contents for the denoise graph
        keys = step_keys(lane, _wshape)
        res.put([name, "spec"], cfg.label())
        res.put([name, "keys"], {r: [list(k) for k in ks] for r, ks in keys.items()})
        log: list = []

        def measure(tag: str, ref=None):
            """(ms, actions) of the denoise graph in the current state; ms None if it failed a check."""
            try:
                lane._ensure_weights()
                with torch.inference_mode(), lane.expert.using_schedule(lane.schedule):
                    g = lane._capture(lane._denoise)
                ms = time_graph(torch, g, args.iters, args.reps)
                a1 = lane.pooler.actions.clone()
                g.replay()
                torch.cuda.synchronize()
                same = torch.equal(a1, lane.pooler.actions)
                del g
            except Exception as e:  # noqa: BLE001  (compile or launch failure of one candidate)
                log.append({"tag": tag, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                print(f"  {tag}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return None, None
            drift = None if ref is None else float((a1.float() - ref.float()).norm() / ref.float().norm())
            ok = same and (drift is None or drift <= args.max_drift)
            log.append({"tag": tag, "ms": round(ms, 4), "deterministic": same, "drift": drift, "ok": ok})
            if not ok:
                print(f"  {tag}: REJECTED (deterministic {same}, drift {drift})", flush=True)
            return (ms if ok else None), a1

        prod_ms, ref = measure("production")
        print(f"{name}: production denoise {prod_ms:.4f} ms", flush=True)
        best_attn = (DEFAULT_ATTN_CONFIG, False, dict(plain))
        if winners["attn"] is not None:
            w = winners["attn"]
            best_attn = (AttnConfig(*w["config"]), w["preload"], {k: w.get(k, v) for k, v in plain.items()})

        def attn_sweep(cands, tag):
            scored = []
            for cand in cands:
                c, pre = cand[0], cand[1]
                opts = cand[2] if len(cand) > 2 else dict(plain)
                set_state(True, c, pre, opts)
                extra = "" if opts == plain else f" x{opts['pre_blocks']} bal={opts['balanced']} coop={opts['coop']}"
                ms, _ = measure(f"{tag} attn {tuple(c)} preload={pre}{extra}", ref)
                if ms is not None:
                    scored.append((ms, c, pre, opts))
            scored.sort(key=lambda t: t[0])
            return scored

        if n_spec == 0 and args.attn_variants and args.base:
            prev = []  # the base file's last attention sweep of its first spec, best first
            first = next((v for k, v in base.items() if isinstance(v, dict) and "measurements" in v), None)
            for m in (first or {}).get("measurements", []):
                t = m.get("tag", "")
                if m.get("ok") and t.startswith(("1 attn", "3 attn")):
                    cfg_txt = t[t.index("(") + 1 : t.index(")")]
                    prev.append((t[0], m["ms"], AttnConfig(*(int(v) for v in cfg_txt.split(",")))))
            stage = max((p[0] for p in prev), default=None)
            top = []
            for _, _, c in sorted([p for p in prev if p[0] == stage], key=lambda p: p[1]):
                if c not in top:
                    top.append(c)
            top = top[: args.attn_variants] or [best_attn[0]]
            set_state(True, *best_attn)
            ms_base, _ = measure("base attention", ref)
            print(f"{name}: base attention {tuple(best_attn[0])} preload={best_attn[1]}: {ms_base} ms; variants of "
                  f"{len(top)} configs", flush=True)
            again = attn_sweep(variant_cands(top), "v")
            if again and (ms_base is None or again[0][0] < ms_base):
                best_attn = (again[0][1], again[0][2], again[0][3])
            print(f"{name}: attention -> {attn_entry(best_attn)}: {again[0][0] if again else None} ms", flush=True)
            winners["attn"] = attn_entry(best_attn)
            res.put(["attn"], winners["attn"])

        scored = []
        if n_spec == 0 and winners["attn"] is None:
            set_state(True, *best_attn)
            ms, _ = measure("splitk defaults", ref)
            print(f"{name}: split-K at default tiles {ms} ms", flush=True)
            scored = attn_sweep([(c, pre) for c in attn_configs() for pre in (False, True)], "1")
            if scored:
                best_attn = (scored[0][1], scored[0][2], scored[0][3])
                print(f"{name}: attention {tuple(best_attn[0])} preload={best_attn[1]}: {scored[0][0]:.4f} ms "
                      f"(default {next((s[0] for s in scored if s[1] == DEFAULT_ATTN_CONFIG and not s[2]), None)})",
                      flush=True)
        set_state(True, *best_attn)
        for role in ROLES:
            for key in keys[role]:
                skey = ",".join(str(int(v)) for v in key)
                if skey in winners["splitk"]:
                    continue
                best = None
                for c in sg.splitk_configs(*key):
                    sg.TUNED_SPLITK[key] = c
                    ms, _ = measure(f"2 {role} {skey} {tuple(c)}", ref)
                    if ms is not None and (best is None or ms < best[0]):
                        best = (ms, c)
                if best is None:
                    sg.TUNED_SPLITK.pop(key, None)
                    print(f"{name}: {role} {skey}: no candidate passed", flush=True)
                    continue
                sg.TUNED_SPLITK[key] = best[1]
                winners["splitk"][skey] = list(best[1])
                res.put(["splitk"], winners["splitk"])  # kept if the job ends early
                print(f"{name}: {role} {skey} -> {tuple(best[1])}: {best[0]:.4f} ms", flush=True)
        with lane.expert.using_schedule(lane.schedule) as sch:
            parallel = isinstance(sch, ParallelSchedule)
        if parallel and rows_on:
            m_rows = max(len(ns) for ns in sch.nodes) * expert.horizon

            def rows_sweep(key, skey, role, cands, tag, best):
                for c in cands:
                    sg.TUNED_ROWS_SPLITK[key] = c
                    ms, _ = measure(f"{tag} {role} {skey} bm={c[0]} {tuple(c[1])}", ref)
                    if ms is not None and (best is None or ms < best[0]):
                        best = (ms, c)
                return best

            for role in ROLES:
                for key in keys[role]:
                    skey = ",".join(str(int(v)) for v in key)
                    if skey in winners["rows"]:
                        continue
                    d = sg.rows_splitk_config(*key, m_rows)
                    best = rows_sweep(key, skey, role, [d] + [c for c in sg.rows_splitk_configs(*key, m_rows) if c != d],
                                      "R", None)
                    if best is not None:
                        fine = [c for c in sg.rows_splitk_configs(*key, m_rows, around=best[1]) if c != best[1]]
                        best = rows_sweep(key, skey, role, fine, "RF", best)
                    if best is None:
                        sg.TUNED_ROWS_SPLITK.pop(key, None)
                        print(f"{name}: rows {role} {skey}: no candidate passed", flush=True)
                        continue
                    sg.TUNED_ROWS_SPLITK[key] = best[1]
                    winners["rows"][skey] = [best[1][0], *best[1][1]]
                    res.put(["rows"], winners["rows"])
                    print(f"{name}: rows {role} {skey} -> block_m {best[1][0]} {tuple(best[1][1])}: {best[0]:.4f} ms",
                          flush=True)
            if winners["nodes_attn"] is None:
                best = None
                for c in NODES_ATTN_SWEEP:
                    expert.set_nodes_attn_config(NodesAttnConfig(*c))
                    ms, _ = measure(f"RA nodes_attn {c}", ref)
                    if ms is not None and (best is None or ms < best[0]):
                        best = (ms, c)
                if best is not None:
                    winners["nodes_attn"] = list(best[1])
                    res.put(["nodes_attn"], winners["nodes_attn"])
                    print(f"{name}: nodes attention -> {best[1]}: {best[0]:.4f} ms", flush=True)
            if winners["nodes_attn"] is not None:
                expert.set_nodes_attn_config(NodesAttnConfig(*winners["nodes_attn"]))
        if n_spec == 0 and scored and winners["attn"] is None:
            top = [(c, pre) for _, c, pre, _ in scored[: args.attn_top]]
            again = attn_sweep(top, "3")
            if again:
                best_attn = (again[0][1], again[0][2], again[0][3])
            winners["attn"] = attn_entry(best_attn)
            res.put(["attn"], winners["attn"])
        set_state(True, *best_attn)
        finals = {"production": [], "tuned": []}
        for _ in range(args.final_reps):
            set_state(False, DEFAULT_ATTN_CONFIG, False)
            ms, _ = measure("final production", ref)
            finals["production"].append(ms)
            set_state(True, *best_attn)
            ms, act = measure("final tuned", ref)
            finals["tuned"].append(ms)
        drift = float((act.float() - ref.float()).norm() / ref.float().norm()) if act is not None else None
        summary = {k: statistics.median([v for v in vs if v is not None] or [float("nan")]) for k, vs in finals.items()}
        print(f"{name}: production {summary['production']:.4f} ms, tuned {summary['tuned']:.4f} ms, "
              f"drift {drift}", flush=True)
        res.put([name, "result"], {"production_ms": summary["production"], "tuned_ms": summary["tuned"],
                                   "final_runs": finals, "drift": drift, "attn": attn_entry(best_attn),
                                   "splitk": {",".join(str(int(v)) for v in k): list(sg.TUNED_SPLITK[k])
                                              for ks in keys.values() for k in ks if k in sg.TUNED_SPLITK}})
        res.put([name, "measurements"], log)
        set_state(False, DEFAULT_ATTN_CONFIG, False)
    res.put(["splitk"], winners["splitk"])
    res.put(["attn"], winners["attn"])
    res.put(["rows"], winners["rows"])
    res.put(["nodes_attn"], winners["nodes_attn"])
    print(f"tuned configs in {args.out} ({time.time() - t0:.0f} s)", flush=True)


def step_keys(lane, wshape) -> dict[str, list[tuple[int, int, int, bool]]]:
    """Per GEMM role, the distinct (N, K, WFMT, GELU_MUL) of the expert's 18 layers, with the lane's kernels."""
    ex = lane.expert
    keys: dict[str, list] = {r: [] for r in ROLES}
    with lane._kernels():
        for layer in ex.layers:
            mods = {"qkv": layer.self_attn.qkv_proj, "o": layer.self_attn.o_proj, "gate_up": layer.mlp.gate_up_proj,
                    "down": layer.mlp.down_proj}
            for role, mod in mods.items():
                n, k, wfmt = wshape(ex._w(mod))
                gelu = role == "gate_up"
                key = (n // 2 if gelu else n, k, wfmt, gelu)
                if key not in keys[role]:
                    keys[role].append(key)
    return keys


def time_graph(torch, g, iters: int, reps: int) -> float:
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / iters)
    return statistics.median(ts)


if __name__ == "__main__":
    main()
