#!/usr/bin/env python
"""Print the shell exports that switch on each fast-lane kernel path the measurements support (eval in job scripts).

  PI05_SPLITK=1 PI05_TUNED_STEP=<file>   if bench/tune_step.py found the tuned denoise faster (S6: at least 1%) and
                                         scripts/parity.py with them (results/parity_tuned.json) matches JAX as well
                                         as the baseline does (rel L2 max < 0.02, all tokens equal, grippers agree);
                                         <file> is --step (the newest tuning, which includes the older winners)
  PI05_VIT_TRITON=1                      if bench/tune_vit.py's lane check found the Triton SigLIP faster for both
                                         lanes, with image tokens within 0.02 (lossless) / 0.05 (8-bit) rel L2
  PI05_PREFIX_TRITON=1                   if its sweep found the Triton GEMM >= 3% faster for the prefix qkv + o AND
                                         the lane agreed: the S6 prefix stage of --ladder-on (run with the flag) at
                                         least 1% under that of --ladder-off (without). Job 1354: the sweep said 7%
                                         faster, the lane 2.7% slower (4.95 against 4.82 ms), so lane evidence decides.
  PI05_PREFIX_TRITON_FP8=1               likewise for the prefix fp8 gate_up + down (no lane run yet: off)
  PI05_VIT_ATTN=1                        if --vit has a "lane2" check (bench/tune_vit.py --check-lane2) where the
                                         --spec lane's vision stage with vit_attention is at least 1% under that with
                                         FlashAttention-2 and its image tokens are within 0.01 rel L2 of FA2's
  PI05_FAST_ATTN=triton                  if that check's prefix stage with the tuned Triton prefix attention
                                         ("prefix_attn" in --vit, loaded by the lane) is at least 1% under that with
                                         FA2 and the two backends' K/V stashes are within 0.02 rel L2 on every frame
                                         (else fa2)
  PI05_TUNED_VIT=results/tuned_vit.json

  eval "$(python -I bench/lane_flags.py [--step results/tuned_step.json])"
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shlex

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(path: pathlib.Path):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", default=str(ROOT / "results/tuned_step.json"))
    p.add_argument("--step-ref", default=str(ROOT / "results/tuned_step.json"),
                   help="the tuning whose S6 timings decide (the first one, with the production comparison)")
    p.add_argument("--vit", default=str(ROOT / "results/tuned_vit.json"))
    p.add_argument("--parity", default=str(ROOT / "results/parity_tuned.json"))
    p.add_argument("--ladder-on", default=str(ROOT / "results/ladder_vit.json"))
    p.add_argument("--ladder-off", default=str(ROOT / "results/ladder_tuned.json"))
    args = p.parse_args()
    flags, notes = {}, []

    step, par = load(pathlib.Path(args.step_ref)), load(pathlib.Path(args.parity))
    on = False
    try:
        r = step["S6"]["result"]
        faster = bool(step.get("splitk")) and r["tuned_ms"] < 0.99 * r["production_ms"]
        s = par["summary"]
        ok = s["tokens_all_equal"] and s["norm_rel_l2_max"] < 0.02 and s["gripper_agree_mean"] == 1.0
        on = faster and ok
        notes.append(f"denoise: tuned {r['tuned_ms']:.4f} vs production {r['production_ms']:.4f} ms, JAX parity rel L2 "
                     f"max {s['norm_rel_l2_max']:.4g} -> split-K {on}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"denoise: no usable tuning/parity results ({type(e).__name__}: {e}) -> split-K off")
    flags["PI05_SPLITK"] = on

    vit = load(pathlib.Path(args.vit))
    vit_on = pre_on = pre8_on = False
    try:
        sw, lane = vit.get("sweep", {}), vit.get("lane", {})

        def gain(weights):  # (ours, vLLM) us over the stage's calls
            try:
                return (sum(w * sw[n]["best"]["us"] for n, w in weights.items()),
                        sum(w * sw[n]["vllm_us"] for n, w in weights.items()))
            except Exception:  # noqa: BLE001
                return None

        ll, sp = lane.get("lossless", {}), lane.get("spec", {})
        v, v8 = ll.get("vision_stage_ms", {}), sp.get("vision_stage_ms", {})
        vit_on = (ll.get("rel_l2_max", 1) < 0.02 and sp.get("rel_l2_max", 1) < 0.05
                  and v.get("triton", 1e9) < v.get("vllm", 0) and v8.get("triton", 1e9) < v8.get("vllm", 0))
        g, g8 = gain({"p_qkv": 18, "p_o": 16}), gain({"p_gate_up_fp8": 16, "p_down_fp8": 16})
        lane_pre = None
        try:
            on_l, off_l = load(pathlib.Path(args.ladder_on)), load(pathlib.Path(args.ladder_off))
            lane_pre = (on_l["rungs"]["S6"]["stages_ms"]["prefix"], off_l["rungs"]["S6"]["stages_ms"]["prefix"])
        except Exception:  # noqa: BLE001
            pass
        pre_on = bool(g and g[0] < 0.97 * g[1] and lane_pre and lane_pre[0] < 0.99 * lane_pre[1])
        pre8_on = False  # needs its own lane run (job 1354's sweep: Triton slower than vLLM's kernels anyway)
        notes.append(f"prefix stage in the lane (with, without Triton GEMMs) ms {lane_pre}")
        notes.append(f"vision stage ms lossless {v}, 8-bit {v8}, rel L2 max {ll.get('rel_l2_max')} / "
                     f"{sp.get('rel_l2_max')} -> Triton SigLIP {vit_on}; prefix bf16 (ours, vLLM) us {g} -> {pre_on}; "
                     f"prefix fp8 {g8} -> {pre8_on}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"vision/prefix: no usable results/tuned_vit.json ({type(e).__name__}: {e}) -> off")
    flags.update(PI05_VIT_TRITON=vit_on, PI05_PREFIX_TRITON=pre_on, PI05_PREFIX_TRITON_FP8=pre8_on)

    attn_on = False
    try:
        l2 = (vit or {}).get("lane2", {})
        fa, at = l2["fa2"], l2["attn"]
        attn_on = vit_on and at["vision_stage_ms"] < 0.99 * fa["vision_stage_ms"] and at["rel_l2_max"] < 0.01
        notes.append(f"SigLIP attention: vision stage {at['vision_stage_ms']} ms (FA2 {fa['vision_stage_ms']}), image "
                     f"tokens rel L2 max {at['rel_l2_max']:.3g} -> PI05_VIT_ATTN {attn_on}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"SigLIP attention: no lane2 check in --vit ({type(e).__name__}: {e}) -> off")
    flags["PI05_VIT_ATTN"] = attn_on

    fast_attn = "fa2"
    try:
        pa = (vit or {}).get("lane2", {})["prefix_attn"]
        ms = pa["prefix_ms"]
        if ms["triton"] < 0.99 * ms["fa2"] and pa["stash_rel_l2_max"] < 0.02:
            fast_attn = "triton"
        notes.append(f"prefix attention: prefix stage {ms} ms, stash rel L2 max {pa['stash_rel_l2_max']:.3g}, config "
                     f"{pa['config']} balanced={pa['balanced']} -> PI05_FAST_ATTN={fast_attn}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"prefix attention: no lane2 prefix check in --vit ({type(e).__name__}: {e}) -> fa2")

    for n in notes:
        print("echo " + shlex.quote(n))
    for k, v in flags.items():
        print(f"export {k}={int(v)}")
    if flags["PI05_SPLITK"]:
        print(f"export PI05_TUNED_STEP={shlex.quote(args.step)}")
    else:
        print("unset PI05_TUNED_STEP")
    print(f"export PI05_TUNED_VIT={shlex.quote(args.vit)}")
    print(f"export PI05_FAST_ATTN={fast_attn}")


if __name__ == "__main__":
    main()
