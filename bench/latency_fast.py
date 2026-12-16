"""Phase 1 fast lane: kernel checks, parity, latency, stage split, graph size, kernel profile.

  scripts/gpu_run.sh python bench/latency_fast.py [--quick] [--attn fa2|triton]

Sections (each guarded; results/phase1_fast.json is rewritten after every value, so a crash keeps the rest):
  kernels   prefix_kernels against vLLM's native IR ops, eager and compiled by Inductor (what the vLLM prefix runs),
            counted in bf16 ulps; PrefixAttention (fa2, triton) against vLLM's own FA2 call and an fp32 reference,
            with NaN in the unused stash rows; attention timings.
  parity    fast lane vs the vLLM path (same noise; bit-exactness, per-layer K/V) and both vs the JAX golden set
            with parity.py's metrics; extra DROID frames; replay determinism.
  latency   fast.infer from prepared inputs (wall; GPU by events; host = wall - GPU), the full policy path
            (codec + fast lane), and the vLLM path re-measured in the same job.
  graph     per-stage GPU time, node counts of the captured graph, kernel table of one replay (torch.profiler).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench._phase0_common import ROOT, Results, graph_time_us, guarded  # noqa: E402


def pcts(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(v.size), "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90)),
            "p99": float(np.percentile(v, 99)), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def rel_l2(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def ulps(a, b) -> dict:
    """bf16 tensors of equal shape: elements that differ, and the largest difference in bf16 ulps."""
    import torch

    def mono(t):
        i = t.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)

    d = (mono(a) - mono(b)).abs()
    return {"n": int(d.numel()), "mismatch": int((d > 0).sum()), "max_ulp": int(d.max()) if d.numel() else 0}


# ----------------------------------------------------------------------------------------------- kernels


def check_norm_act(res: Results) -> None:
    import torch
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)
    from vllm import ir

    from pi05_vllm.ops.prefix_kernels import add_rmsnorm, gelu_mul

    torch.manual_seed(0)
    dev, eps = "cuda", 1e-6
    native_add = ir.ops.fused_add_rms_norm.impls["native"].impl_fn
    native = ir.ops.rms_norm.impls["native"].impl_fn
    comp_add = torch.compile(native_add, dynamic=False)
    comp = torch.compile(native, dynamic=False)
    for m in (576, 720):
        n = 2048
        x = (torch.randn(m, n, device=dev) * 3).bfloat16()
        r = (torch.randn(m, n, device=dev) * 20).bfloat16()
        w32 = torch.randn(n, device=dev) * 0.3 + 1.0
        e_out, e_res = native_add(x, r.clone(), w32, eps)
        c_out, c_res = comp_add(x, r.clone(), w32, eps)
        r_ours = r.clone()
        o_out = add_rmsnorm(x, r_ours, w32, eps)
        res.put(["kernels", "add_rmsnorm", f"m{m}"], {
            "ours_vs_inductor": ulps(o_out, c_out), "ours_vs_eager": ulps(o_out, e_out),
            "inductor_vs_eager": ulps(c_out, e_out), "residual_vs_inductor": ulps(r_ours, c_res),
            "us_ours": graph_time_us(lambda i: add_rmsnorm(x, r_ours, w32, eps), 50),
            "us_inductor": graph_time_us(lambda i: comp_add(x, r, w32, eps), 50),
        })
        e1, c1, o1 = native(x, w32, eps), comp(x, w32, eps), add_rmsnorm(x, None, w32, eps)
        res.put(["kernels", "rmsnorm", f"m{m}"], {"ours_vs_inductor": ulps(o1, c1), "ours_vs_eager": ulps(o1, e1),
                                                  "inductor_vs_eager": ulps(c1, e1)})

    def gelu_native(t):  # GeluAndMul("tanh").forward_native
        d = t.shape[-1] // 2
        return torch.nn.functional.gelu(t[..., :d], approximate="tanh") * t[..., d:]

    comp_gelu = torch.compile(gelu_native, dynamic=False)
    for m in (576, 720):
        gu = (torch.randn(m, 32768, device=dev) * 2).bfloat16()
        o, c, e = gelu_mul(gu), comp_gelu(gu), gelu_native(gu)
        cuda_op = torch.empty_like(o)
        torch.ops._C.gelu_tanh_and_mul(cuda_op, gu)
        res.put(["kernels", "gelu_mul", f"m{m}"], {
            "ours_vs_inductor": ulps(o, c), "ours_vs_eager": ulps(o, e), "inductor_vs_eager": ulps(c, e),
            "ours_vs_vllm_cuda_op": ulps(o, cuda_op),
            "us_ours": graph_time_us(lambda i: gelu_mul(gu), 50),
            "us_inductor": graph_time_us(lambda i: comp_gelu(gu), 50),
        })
    torch.cuda.empty_cache()


def check_attention(res: Results) -> None:
    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    from pi05_vllm.ops.dense_attn import PrefixAttention, prefix_attention_reference

    torch.manual_seed(1)
    dev, h, d, slots = torch.device("cuda"), 8, 256, 1040
    for p in (561, 700):
        pb = (p + 15) // 16 * 16
        qkv = (torch.randn(pb, (h + 2) * d, device=dev) * 2).bfloat16()
        q = qkv[:, : h * d].contiguous()
        kv = torch.full((slots, 2 * d), float("nan"), device=dev, dtype=torch.bfloat16)  # unused rows: NaN
        kv[:pb, :d] = qkv[:, h * d : (h + 1) * d]
        kv[:pb, d:] = qkv[:, (h + 1) * d :]
        kv_view = kv[:pb]
        plen = torch.tensor([p], dtype=torch.int32, device=dev)
        # The vLLM path: EncoderOnlyAttention -> FlashAttentionImpl._forward_encoder_attention on the P real rows.
        cu = torch.tensor([0, p], dtype=torch.int32, device=dev)
        ref_v = flash_attn_varlen_func(
            q=q[:p].view(p, h, d), k=kv[:p, :d].contiguous().unsqueeze(1), v=qkv[:p, (h + 1) * d :].unsqueeze(1),
            max_seqlen_q=p, cu_seqlens_q=cu, max_seqlen_k=p, cu_seqlens_k=cu, softmax_scale=d**-0.5, causal=False,
            window_size=None, softcap=0, fa_version=2, num_splits=0,
        ).view(p, h * d)
        ref32 = prefix_attention_reference(q[:p], kv_view, p, h, d)
        row = {"p": p, "pb": pb}
        for backend in ("fa2", "triton"):
            att = PrefixAttention(max_tokens=pb, num_heads=h, head_dim=d, device=dev, backend=backend)
            att.set_prefix_len(plen)
            out = att(q, kv, plen)
            row[backend] = {
                "finite": bool(torch.isfinite(out).all()),
                "vs_vllm_fa2": ulps(out[:p], ref_v),
                "vs_ref_rel_l2": float((out[:p].float() - ref32.float()).norm() / ref32.float().norm()),
                "us": graph_time_us(lambda i: att(q, kv, plen), 20),
            }
        row["vllm_fa2_vs_ref_rel_l2"] = float((ref_v.float() - ref32.float()).norm() / ref32.float().norm())
        res.put(["kernels", "attention", f"p{p}"], row)
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------- end to end


def categorize(name: str) -> str:
    n = name.lower()
    if "flash" in n or "attn" in n:
        return "attention"
    if any(s in n for s in ("gemm", "cutlass", "nvjet", "cublas", "sm90_", "sm100_", "sm120_", "ampere_", "xmma")):
        return "gemm"
    if "skinny" in n:
        return "gemm_skinny"
    if "rmsnorm" in n or "adarms" in n or "layer_norm" in n or "layernorm" in n:
        return "norm"
    if "gelu" in n:
        return "activation"
    if "rope" in n:
        return "rope_stash"
    if "conv" in n or "im2col" in n or "implicit" in n:
        return "conv"
    if "triton" in n:
        return "inductor_or_triton"
    if "memcpy" in n or "memset" in n or "copy" in n or "elementwise" in n or "cat" in n or "fill" in n:
        return "copy_elementwise"
    return "other"


def kernel_table(fn, reps: int) -> dict:
    """torch.profiler over `reps` calls of fn: per-call kernel count and GPU time by category, top kernels."""
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    agg: dict[str, list] = {}
    for e in prof.events():  # device-side activity only (kernels, memcpy, memset): no double counting via CPU ops
        if e.device_type != DeviceType.CUDA:
            continue
        a = agg.setdefault(e.name, [0, 0.0])
        a[0] += 1
        a[1] += e.time_range.elapsed_us()
    rows = [(name, c / reps, us / reps) for name, (c, us) in agg.items()]
    cats: dict[str, dict] = {}
    for name, count, us in rows:
        c = cats.setdefault(categorize(name), {"kernels": 0.0, "us": 0.0})
        c["kernels"] += count
        c["us"] += us
    rows.sort(key=lambda r: -r[2])
    return {
        "kernels_per_call": round(sum(r[1] for r in rows), 1),
        "gpu_us_per_call": round(sum(r[2] for r in rows), 1),
        "by_category": {k: {"kernels": round(v["kernels"], 1), "us": round(v["us"], 1)}
                        for k, v in sorted(cats.items(), key=lambda kv: -kv[1]["us"])},
        "top": [{"name": n[:140], "per_call": round(c, 2), "us": round(u, 1)} for n, c, u in rows[:30]],
    }


def run_e2e(res: Results, args) -> None:
    import torch
    from vllm import PoolingParams

    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath, graph_node_counts
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.samples import client_side, droid_frames, droid_observation, gate_noise

    t0 = time.time()
    llm = make_llm(args.model)
    res.put(["e2e", "engine_load_s"], round(time.time() - t0, 1))
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    t0 = time.time()
    fast = Pi05FastPath.from_llm(llm, attn_backend=args.attn)
    policy = FastDroidPolicy(fast, codec)
    res.put(["e2e", "fastpath"], {"attn": fast.attn.backend, "fa": fast.attn.fa, "pdl": fast.pdl,
                                  "build_s": round(time.time() - t0, 2)})

    def vllm_actions(obs, nz):
        prompt = codec.prompt(codec.observation(obs))
        params = PoolingParams(task="token_embed", extra_kwargs={"noise": np.asarray(nz).tolist()})
        out = llm.encode(prompt, pooling_params=params, pooling_task="token_embed", use_tqdm=False)
        return out[0].outputs.data.float().cpu().numpy(), len(prompt["prompt_token_ids"]) + fast.img_tokens

    # ---------------------------------------------------------------- parity against the JAX golden set
    def parity():
        g = np.load(args.golden)
        meta = json.loads(str(g["meta"]))
        frames = droid_frames() if meta.get("source") == "droid" else None
        get_obs = (lambda i: frames[i]) if frames is not None else droid_observation
        rows = []
        for i in range(meta["num"]):
            obs, nz = get_obs(i), g["noise"][i].astype(np.float32)
            a_v, pl = vllm_actions(obs, nz)
            if i == 0:
                stash_v = llm.apply_model(lambda m: m.kv_stash[:, :pl].clone())[0]
            imgs, ids = policy.prepare(obs)
            t0 = time.perf_counter()
            a_f = fast.infer(imgs, ids, noise=nz)  # first call of a bucket captures its graph
            first_ms = (time.perf_counter() - t0) * 1e3
            ref = g["actions_norm"][i]
            r_f, r_v = codec.actions(a_f), codec.actions(a_v)
            row = {
                "i": i, "prompt_len": pl, "first_call_ms": round(first_ms, 1),
                "fast_vs_vllm_bitexact": bool(np.array_equal(a_f, a_v)),
                "fast_vs_vllm_max_abs": float(np.abs(a_f - a_v).max()),
                "fast_vs_vllm_rel_l2": rel_l2(a_f, a_v),
                "fast_norm_rel_l2": rel_l2(a_f, ref), "vllm_norm_rel_l2": rel_l2(a_v, ref),
                "fast_norm_cosine": cosine(a_f, ref), "vllm_norm_cosine": cosine(a_v, ref),
                "fast_robot_max_abs": float(np.abs(r_f - g["actions"][i]).max()),
                "vllm_robot_max_abs": float(np.abs(r_v - g["actions"][i]).max()),
                "fast_gripper_agree": float(np.mean((r_f[:, 7] > 0.5) == (g["actions"][i][:, 7] > 0.5))),
            }
            if i == 0:
                stash_f = fast.stash[:, :pl].clone()
                kv = []
                for layer in range(stash_f.shape[0]):
                    kv.append({"k": ulps(stash_f[layer, :, :256], stash_v[layer, :, :256]),
                               "v": ulps(stash_f[layer, :, 256:], stash_v[layer, :, 256:])})
                row["kv_layers_bitexact"] = sum(1 for x in kv if x["k"]["mismatch"] == 0 and x["v"]["mismatch"] == 0)
                row["kv_first_mismatch_layer"] = next(
                    (j for j, x in enumerate(kv) if x["k"]["mismatch"] or x["v"]["mismatch"]), None)
                row["kv"] = kv
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "kv"}), flush=True)
        summary = {
            "n": len(rows),
            "bitexact": sum(r["fast_vs_vllm_bitexact"] for r in rows),
            "fast_vs_vllm_max_abs": max(r["fast_vs_vllm_max_abs"] for r in rows),
            "fast_norm_rel_l2_mean": float(np.mean([r["fast_norm_rel_l2"] for r in rows])),
            "vllm_norm_rel_l2_mean": float(np.mean([r["vllm_norm_rel_l2"] for r in rows])),
            "fast_norm_cosine_min": min(r["fast_norm_cosine"] for r in rows),
            "vllm_norm_cosine_min": min(r["vllm_norm_cosine"] for r in rows),
            "fast_robot_max_abs": max(r["fast_robot_max_abs"] for r in rows),
            "vllm_robot_max_abs": max(r["vllm_robot_max_abs"] for r in rows),
            "fast_gripper_agree_mean": float(np.mean([r["fast_gripper_agree"] for r in rows])),
        }
        return {"summary": summary, "rows": rows}

    guarded(res, ["e2e", "parity_golden"], parity)

    frames = droid_frames()

    def parity_frames():
        out, bitexact, worst = [], 0, 0.0
        for i in range(min(args.frames, len(frames))):
            nz = gate_noise(i, 0)
            a_v, _ = vllm_actions(frames[i], nz)
            imgs, ids = policy.prepare(frames[i])
            a_f = fast.infer(imgs, ids, noise=nz)
            bitexact += bool(np.array_equal(a_f, a_v))
            worst = max(worst, float(np.abs(a_f - a_v).max()))
            out.append(rel_l2(a_f, a_v))
        imgs, ids = policy.prepare(frames[0])
        a1 = fast.infer(imgs, ids, noise=gate_noise(0, 0))
        a2 = fast.infer(imgs, ids, noise=gate_noise(0, 0))
        return {"n": len(out), "bitexact": bitexact, "max_abs": worst, "rel_l2_max": max(out),
                "rel_l2_mean": float(np.mean(out)), "replay_deterministic": bool(np.array_equal(a1, a2))}

    guarded(res, ["e2e", "parity_frames"], parity_frames)

    # ---------------------------------------------------------------- latency
    sent = [client_side(frames[i % len(frames)]) for i in range(32)]  # what the openpi DROID client sends
    prepped = [policy.prepare(o) for o in sent]
    fast.capture(sorted({len(ids) for _, ids in prepped}))
    res.put(["e2e", "buckets"], sorted(fast.graphs))
    res.put(["e2e", "max_memory_allocated_gb"], round(torch.cuda.max_memory_allocated() / 2**30, 2))
    noises = np.random.default_rng(0).standard_normal((64, fast.horizon, fast.action_dim)).astype(np.float32)

    def latency():
        out = {}
        for i in range(args.warmup):
            fast.infer(*prepped[i % len(prepped)])
        wall = []
        for i in range(args.iters):
            imgs, ids = prepped[i % len(prepped)]
            t = time.perf_counter()
            fast.infer(imgs, ids)  # fresh host-RNG noise, as deployed
            wall.append((time.perf_counter() - t) * 1e3)
        out["infer_wall_ms"] = pcts(wall)
        fast.time_gpu = True
        wall, gpu = [], []
        for i in range(args.iters):
            imgs, ids = prepped[i % len(prepped)]
            t = time.perf_counter()
            fast.infer(imgs, ids, noise=noises[i % len(noises)])
            wall.append((time.perf_counter() - t) * 1e3)
            gpu.append(fast.last_gpu_ms)
        fast.time_gpu = False
        out["timed_wall_ms"] = pcts(wall)
        out["gpu_ms"] = pcts(gpu)
        out["host_ms"] = pcts(np.asarray(wall) - np.asarray(gpu))
        wall = []
        for i in range(args.iters):
            t = time.perf_counter()
            policy.infer(sent[i % len(sent)])  # decode, normalise, tokenize, fast lane, unnormalise
            wall.append((time.perf_counter() - t) * 1e3)
        out["policy_wall_ms"] = pcts(wall)
        return out

    guarded(res, ["e2e", "latency"], latency)

    def baseline():
        for i in range(10):
            llm.encode({"data": {**sent[i % len(sent)], "seed": i}}, pooling_task="plugin", use_tqdm=False)
        wall = []
        for i in range(args.baseline_iters):
            t = time.perf_counter()
            llm.encode({"data": {**sent[i % len(sent)], "seed": i}}, pooling_task="plugin", use_tqdm=False)
            wall.append((time.perf_counter() - t) * 1e3)
        return {"vllm_plugin_wall_ms": pcts(wall)}

    if args.baseline_iters:
        guarded(res, ["e2e", "baseline"], baseline)

    # ---------------------------------------------------------------- graph
    t_main = len(prepped[0][1])
    tb = fast.bucket(t_main)
    guarded(res, ["e2e", "stages_ms"], lambda: {k: round(v, 4) for k, v in fast.profile_stages(t_main).items()})
    guarded(res, ["e2e", "graph_nodes"], lambda: graph_node_counts(fast.graphs[tb]))
    fast.infer(*prepped[0])
    guarded(res, ["e2e", "kernels_fast"], lambda: kernel_table(fast.graphs[tb].replay, 10))
    guarded(res, ["e2e", "kernels_vllm"], lambda: kernel_table(
        lambda: llm.encode({"data": {**sent[0], "seed": 0}}, pooling_task="plugin", use_tqdm=False), 3))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--golden", default=str(ROOT / "golden/pi05_droid_golden.npz"))
    p.add_argument("--attn", default=None, help="fa2 (default) | triton")
    p.add_argument("--frames", type=int, default=24, help="extra DROID frames for fast-vs-vLLM parity")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--baseline-iters", type=int, default=200)
    p.add_argument("--skip-kernels", action="store_true")
    p.add_argument("--quick", action="store_true", help="200 iterations, 8 frames, 50 baseline calls")
    p.add_argument("--out", default=str(ROOT / "results/phase1_fast.json"))
    args = p.parse_args()
    if args.quick:
        args.iters, args.frames, args.baseline_iters = 200, 8, 50
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    res = Results(args.out)
    res.put(["args"], vars(args))
    if not args.skip_kernels:
        guarded(res, ["kernels", "norm_act_status"], lambda: check_norm_act(res) or "ok")
        guarded(res, ["kernels", "attention_status"], lambda: check_attention(res) or "ok")
    guarded(res, ["e2e", "status"], lambda: run_e2e(res, args) or "ok")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
