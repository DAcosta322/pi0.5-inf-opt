"""Compile the project's Triton kernels for sm_120 on the CPU, with no GPU visible: catches type, lowering, shared
memory and register-spill problems before a queued GPU job reaches them (ptxas ships with Triton).

  CUDA_VISIBLE_DEVICES= .venv/bin/python bench/aot_check.py [skinny_fused] [lane] [act_quant] [nodes]
  AOT_ARCH=89 ...   another target (2026-12-19: sm_89, the L4 / L40S proxy GPUs of bench/proxy_job.sh)
"""
import inspect
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

TARGET = GPUTarget("cuda", int(os.environ.get("AOT_ARCH", "120")), 32)
# PDL (griddepcontrol) exists from sm_90 on; the lanes turn it off below that (fastpath: capability >= (9, 0)).
PDL_CHOICES = (False, True) if TARGET.arch >= 90 else (False,)
FAILS = []
CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/cuobjdump")


def resource_usage(k) -> tuple[str, int]:
    """(registers per thread, local memory bytes) of a compiled kernel, from cuobjdump -res-usage."""
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([CUOBJDUMP, "-res-usage", f.name], capture_output=True, text=True).stdout
    m = re.search(r"REG:(\d+).*?LOCAL:(\d+)", out, re.S)
    return (m.group(1), int(m.group(2))) if m else ("?", 0)


def compile_kernel(fn, signature: dict, constexprs: dict, num_warps=4, num_stages=2, label="", div16=()):
    """signature: arg name -> type ('*bf16', 'i32', 'fp32', ...); constexprs: name -> value (None allowed).
    Pointers are compiled as 16-byte aligned and the ints in div16 as multiples of 16, as the runtime specializes them
    for PyTorch tensors: without that, the compiled kernel (and its shared memory) can differ from the one that runs
    (job 1347: a tile compiled here at 88 KB needed 100 KB on the GPU)."""
    names = fn.arg_names
    defaults = {k: v.default for k, v in inspect.signature(fn.fn).parameters.items()
                if v.default is not inspect.Parameter.empty}
    constexprs = {**{n: defaults[n] for n in names if n not in constexprs and n not in signature and n in defaults},
                  **constexprs}  # a None default (an unused pointer) is a constexpr None, as at run time
    sig = {}
    for n in names:
        if n in constexprs:
            sig[n] = "constexpr"
        elif n in signature:
            sig[n] = signature[n]
        else:
            raise KeyError(f"{label}: no type for {n}")
    attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(names)
             if sig[n].startswith("*") or n in div16}
    src = ASTSource(fn=fn, signature=sig, constexprs=dict(constexprs), attrs=attrs)
    try:
        k = triton.compile(src, target=TARGET, options={"num_warps": num_warps, "num_stages": num_stages})
    except Exception as e:  # noqa: BLE001
        FAILS.append(label)
        print(f"FAIL {label or fn.__name__}: {type(e).__name__}: {str(e)[:2500]}")
        return None
    regs, local = resource_usage(k)
    print(f"OK   {label or fn.__name__}: shared {k.metadata.shared} B, {regs} regs, {local} B local (spills)")
    if local:
        FAILS.append(f"{label}: register spills")
    return k


def skinny_fused_cases():
    from pi05_vllm.ops import skinny_gemm as sg

    base_sig = {
        "a_ptr": "*bf16", "w_ptr": "*bf16", "c_ptr": "*bf16", "scale_ptr": "*bf16", "shift_ptr": "*bf16",
        "gate_ptr": "*bf16", "res_ptr": "*bf16", "pos_ptr": "*i32", "cos_ptr": "*fp32", "sin_ptr": "*fp32",
        "slot_off_ptr": "*i32", "kv_ptr": "*bf16", "ws_ptr": "*fp32", "M": "i32", "N": "i32", "K": "i32",
        "stride_am": "i32", "stride_wn": "i32", "stride_cm": "i32", "stride_rm": "i32", "kv_stride": "i32",
        "max_pos": "i32", "num_slots": "i32", "stride_ws": "i32", "w_row_bytes": "i32", "eps": "fp32",
    }
    wtype = {0: "*bf16", 1: "*fp8e4nv", 2: "*u8"}
    shapes = {"qkv": (2560, 1024, False), "o": (1024, 2048, False), "gate_up": (4096, 1024, True),
              "down": (1024, 4096, False)}
    cases = []
    for name, (n, k, gelu) in shapes.items():
        cfg = sg.fused_config(n, k, gelu_mul=gelu)
        for wfmt in ((0,) if name in ("qkv", "o") else ((0, 1, 2) if TARGET.arch >= 89 else (0, 2))):
            if wfmt == 2 and not ((cfg.block_k <= 128 and 128 % cfg.block_k == 0) or cfg.block_k % 128 == 0):
                print(f"skip {name} wfmt 2: block_k {cfg.block_k}")
                continue
            for pdl in PDL_CHOICES:
                cx = dict(BLOCK_M=16, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k, WFMT=wfmt, NORM_IN=False,
                          GATED_RES=False, QKV_ROPE=False, NUM_Q_HEADS=8, HEAD_DIM=256, GELU_MUL=False, PDL=pdl,
                          PREFETCH=pdl, NCHUNK=128)
                variants = []
                if name == "qkv":
                    variants += [("rope", dict(QKV_ROPE=True)), ("norm+rope", dict(QKV_ROPE=True, NORM_IN=True)),
                                 ("norm+rope,no slot", dict(QKV_ROPE=True, NORM_IN=True, slot_off_ptr=None))]
                elif name == "gate_up":
                    variants += [("norm+gelu", dict(NORM_IN=True, GELU_MUL=True))]
                else:
                    variants += [("gated_res", dict(GATED_RES=True)), ("plain", {})]
                for vname, extra in variants:
                    sig = dict(base_sig, w_ptr=wtype[wfmt])
                    c = dict(cx, **extra)
                    cases.append((f"skinny_fused {name} {vname} wfmt={wfmt} pdl={pdl} cfg={tuple(cfg)}", sig, c,
                                  cfg.num_warps, cfg.num_stages))
    for label, sig, c, nw, ns in cases:
        compile_kernel(sg._skinny_fused_kernel, sig, c, nw, ns, label)


def lane_cases():
    from pi05_vllm.ops import prefix_kernels as pk
    from pi05_vllm.ops.dense_attn import DEFAULT_PREFIX_ATTN_CONFIG as pc
    from pi05_vllm.ops.expert_attn import _expert_attn_kernel

    for pdl in PDL_CHOICES:
        for res in (False, True):
            compile_kernel(pk._add_rmsnorm_kernel,
                           {"x_ptr": "*bf16", "res_ptr": "*bf16", "w_ptr": "*fp32", "out_ptr": "*bf16", "N": "i32",
                            "eps": "fp32"}, dict(HAS_RES=res, BLOCK=2048, PDL=pdl), 8, 1,
                           f"add_rmsnorm res={res} pdl={pdl}")
        compile_kernel(pk._gelu_mul_kernel, {"gu_ptr": "*bf16", "out_ptr": "*bf16", "D": "i32"},
                       dict(BLOCK=1024, PDL=pdl), 4, 1, f"gelu_mul pdl={pdl}")
        sig = {"q_ptr": "*bf16", "kv_ptr": "*bf16", "out_ptr": "*bf16", "wo_ptr": "*fp32", "wml_ptr": "*fp32",
               "lock_ptr": "*i32", "seqlen_ptr": "*i32", "M": "i32", "qk_scale_log2": "fp32"}
        k = compile_kernel(_expert_attn_kernel, sig, dict(D=256, BLOCK_M=pc.block_m, BLOCK_N=pc.block_n,
                                                          SPLITS=pc.splits, M_PAD=4608 * 8, PDL=pdl,
                                                          PRELOAD=False, SUFFIX=15, PRE_BLOCKS=1,
                                                          BALANCED=False, COOP=False, coop_ptr=None,
                                                          N_BIAS=0, BIAS_LOG2=0.0),
                           pc.num_warps, pc.num_stages, f"prefix attention (triton backend) pdl={pdl}")
        if k is not None and k.metadata.shared > 99 * 1024:
            FAILS.append("prefix attention shared memory")
            print(f"FAIL shared memory {k.metadata.shared} B > 99 KB")
    # the prefix attention sweep's candidates nearest the shared-memory limit (one per tile shape), split or balanced
    from pi05_vllm.ops.dense_attn import prefix_attn_configs

    seen = {}
    for c, bal in prefix_attn_configs():
        key = (c.block_m, c.block_n)
        est = c.block_m * 512 + c.num_stages * 2 * c.block_n * 512
        if key not in seen or est > seen[key][0]:
            seen[key] = (est, c, bal or c.splits > 1)
    for _, c, bal in seen.values():
        k = compile_kernel(_expert_attn_kernel, sig, dict(D=256, BLOCK_M=c.block_m, BLOCK_N=c.block_n,
                                                          SPLITS=max(c.splits, 2), M_PAD=4608 * 8, PDL=TARGET.arch >= 90,
                                                          PRELOAD=False, SUFFIX=15, PRE_BLOCKS=1, BALANCED=bal,
                                                          COOP=False, coop_ptr=None, N_BIAS=0, BIAS_LOG2=0.0),
                           c.num_warps, c.num_stages, f"prefix attention sweep {tuple(c)} balanced={bal}")
        if k is not None and k.metadata.shared > 99 * 1024:
            FAILS.append(f"prefix attention sweep {tuple(c)} shared memory")


def nodes_cases():
    """The parallel-in-time expert pass: several timesteps of 15 rows in one launch."""
    from pi05_vllm.ops import fused_adarms as fa
    from pi05_vllm.ops import skinny_gemm as sg
    from pi05_vllm.ops.expert_attn import DEFAULT_NODES_ATTN_CONFIG as nc
    from pi05_vllm.ops.expert_attn import _nodes_attn_kernel

    for pdl in PDL_CHOICES:
        for bm, configs in sg.ROWS_SWEEP.items():
            for n, k, gelu in sg.TUNED_ROWS[bm]:
                for cfg in configs if pdl else [sg.TUNED_ROWS[bm][n, k, gelu]]:
                    if cfg is None:  # cuBLAS
                        continue
                    sig = {"a_ptr": "*bf16", "w_ptr": "*bf16", "c_ptr": "*bf16", "ws_ptr": "*bf16", "lock_ptr": "*bf16",
                           "M": "i32", "N": "i32", "K": "i32", "stride_am": "i32", "stride_wn": "i32", "stride_cm": "i32"}
                    c = dict(BLOCK_M=bm, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k, SPLIT_K=1, GELU_MUL=gelu, PDL=pdl,
                             PREFETCH=pdl, NCHUNK=128)
                    r = compile_kernel(sg._skinny_gemm_kernel, sig, c, cfg.num_warps, cfg.num_stages,
                                       f"gemm M={bm} N={n} K={k} gelu={gelu} pdl={pdl} cfg={tuple(cfg)}")
                    if r is not None and r.metadata.shared > 99 * 1024:
                        FAILS.append(f"gemm M={bm} {n}x{k} shared memory")
                        print(f"FAIL shared memory {r.metadata.shared} B > 99 KB")
        for rows in (0, 15):
            for res in (False, True):
                compile_kernel(fa._gated_res_adarms_kernel,
                               {"h_ptr": "*bf16" if res else "*fp32", "y_ptr": "*bf16" if res else "*fp32", "gate_ptr": "*bf16",
                                "scale_ptr": "*bf16", "shift_ptr": "*bf16", "h_out_ptr": "*bf16", "x_out_ptr": "*bf16",
                                "N": "i32", "eps": "fp32", "cond_stride": "i32"},
                               dict(HAS_RES=res, STORE_H=True, BLOCK=1024, PDL=pdl, ROWS_PER_COND=rows), 4, 1,
                               f"gated_res_adarms rows_per_cond={rows} res={res} pdl={pdl}")
        nblk = -(-120 // nc.block_m)
        compile_kernel(_nodes_attn_kernel,
                       {"q_ptr": "*bf16", "kv_ptr": "*bf16", "skv_ptr": "*bf16", "out_ptr": "*bf16", "wo_ptr": "*fp32",
                        "wml_ptr": "*fp32", "lock_ptr": "*i32", "seqlen_ptr": "*i32", "qk_scale_log2": "fp32"},
                       dict(ROWS=120, H=15, D=256, BLOCK_M=nc.block_m, BLOCK_N=nc.block_n, BLOCK_H=16, SPLITS=nc.splits,
                            NBLK=nblk, M_PAD=10 * nblk * nc.block_m, PDL=pdl), nc.num_warps, nc.num_stages,
                       f"nodes attention pdl={pdl} cfg={tuple(nc)}")


def nodes_sweep_cases():
    """Every attention tile bench/parallel_denoise.py sweeps. A candidate that needs more than 99 KB of shared memory
    cannot launch on this GPU (job 1347 lost its sweep to one)."""
    from bench.parallel_denoise import ATTN_SWEEP
    from pi05_vllm.ops.expert_attn import NodesAttnConfig, _nodes_attn_kernel

    for c in map(NodesAttnConfig._make, ATTN_SWEEP):
        nblk = -(-120 // c.block_m)
        k = compile_kernel(_nodes_attn_kernel,
                           {"q_ptr": "*bf16", "kv_ptr": "*bf16", "skv_ptr": "*bf16", "out_ptr": "*bf16", "wo_ptr": "*fp32",
                            "wml_ptr": "*fp32", "lock_ptr": "*i32", "seqlen_ptr": "*i32", "qk_scale_log2": "fp32"},
                           dict(ROWS=120, H=15, D=256, BLOCK_M=c.block_m, BLOCK_N=c.block_n, BLOCK_H=16, SPLITS=c.splits,
                                NBLK=nblk, M_PAD=10 * nblk * c.block_m, PDL=TARGET.arch >= 90), c.num_warps, c.num_stages,
                           f"nodes attention sweep cfg={tuple(c)}")
        if k is not None:
            print(f"  shared memory {k.metadata.shared} B")
            if k.metadata.shared > 99 * 1024:
                FAILS.append(f"nodes attention {tuple(c)} shared memory")
                print(f"FAIL shared memory {k.metadata.shared} B > 99 KB")


def act_quant_cases():
    from pi05_vllm.ops import act_quant as aq

    for pdl in PDL_CHOICES:
        for res in (False, True):
            compile_kernel(aq._add_rmsnorm_fp8_kernel,
                           {"x_ptr": "*bf16", "res_ptr": "*bf16", "w_ptr": "*fp32", "q_ptr": "*fp8e4nv",
                            "s_ptr": "*fp32", "N": "i32", "eps": "fp32"}, dict(HAS_RES=res, BLOCK=2048, PDL=pdl), 8, 1,
                           f"add_rmsnorm_fp8 res={res} pdl={pdl}")
        for d, nw in ((16384, 16), (4304, 8)):
            compile_kernel(aq._gelu_mul_fp8_kernel, {"gu_ptr": "*bf16", "q_ptr": "*fp8e4nv", "s_ptr": "*fp32",
                                                     "D": "i32"},
                           dict(BLOCK=1 << (d - 1).bit_length(), PDL=pdl), nw, 1, f"gelu_mul_fp8 D={d} pdl={pdl}")


def splitk_cases(full: bool = False):
    """The split-K skinny kernel at every expert shape and weight format: the default config, plus every sweep
    candidate (full=True, section splitk_sweep), as bench/tune_step.py would launch them."""
    from pi05_vllm.ops import skinny_gemm as sg

    wtype = {0: "*bf16", 1: "*fp8e4nv", 2: "*u8"}
    shapes = {"qkv": (2560, 1024, False), "o": (1024, 2048, False), "gate_up": (4096, 1024, True),
              "down": (1024, 4096, False)}
    no_rope = dict(pos_ptr=None, cos_ptr=None, sin_ptr=None, slot_off_ptr=None, kv_ptr=None, ROPE=False,
                   NUM_Q_HEADS=8, HEAD_DIM=256)
    rope_sig = {"pos_ptr": "*i64", "cos_ptr": "*fp32", "sin_ptr": "*fp32", "slot_off_ptr": "*i32", "kv_ptr": "*bf16"}
    def big(c):  # the candidate with the most shared memory (row and weight tiles per stage)
        bm, cf = c
        return cf.num_stages * (bm + (2 if gelu else 1) * cf.block_n) * cf.block_k

    for name, (n, k, gelu) in shapes.items():
        for wfmt in ((0, 1, 2) if TARGET.arch >= 89 else (0, 2)):
            cfgs = sg.splitk_configs(n, k, wfmt, gelu) if full else [sg.splitk_config(n, k, wfmt, gelu)]
            cases = [(16, c) for c in cfgs]
            if wfmt in (0, 1):  # parallel-in-time passes (150 rows): default, largest coarse and fine candidates
                d = sg.rows_splitk_config(n, k, wfmt, gelu, 150)
                cases += [d, max(sg.rows_splitk_configs(n, k, wfmt, gelu, 150), key=big),
                          max(sg.rows_splitk_configs(n, k, wfmt, gelu, 150, around=d), key=big)]
                if full:
                    cases += sg.rows_splitk_configs(n, k, wfmt, gelu, 150)
            for bm, cfg in cases:
                ropes = (False, True) if name == "qkv" and cfg.block_n % 2 == 0 and 256 % cfg.block_n == 0 else (False,)
                for pdl in (((True,) if full or bm > 16 else (False, True)) if TARGET.arch >= 90 else (False,)):
                    for rope in ropes:
                        sig = {"a_ptr": "*bf16", "w_ptr": wtype[wfmt], "c_ptr": "*bf16", "wsc_ptr": "*fp32",
                               "ws_ptr": "*fp32", "lock_ptr": "*i32", "M": "i32", "N": "i32", "K": "i32",
                               "stride_am": "i32", "stride_wn": "i32", "stride_cm": "i32", "stride_wsc": "i32",
                               "kv_stride": "i32", "max_pos": "i32", "num_slots": "i32"}
                        c = dict(BLOCK_M=bm, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k, SPLIT_K=cfg.split_k, WFMT=wfmt,
                                 GELU_MUL=gelu, PDL=pdl, PRELOAD=k // cfg.split_k == cfg.block_k)
                        if rope:
                            sig.update(rope_sig)
                            c.update(ROPE=True, NUM_Q_HEADS=8, HEAD_DIM=256)
                        else:
                            c.update(no_rope)
                        compile_kernel(sg._skinny_splitk_kernel, sig, c, cfg.num_warps, cfg.num_stages,
                                       f"splitk {name} wfmt={wfmt} pdl={pdl} rope={rope} bm={bm} cfg={tuple(cfg)}",
                                       div16=("N", "K", "stride_am", "stride_wn", "stride_cm", "kv_stride"))


def attn_cases(full: bool = False):
    """The expert attention kernel at the production config (PDL off/on, PRELOAD off/on), or every sweep candidate
    (full=True, section attn_sweep) with PDL, as bench/tune_step.py launches them."""
    from pi05_vllm.ops.expert_attn import DEFAULT_ATTN_CONFIG, _expert_attn_kernel, attn_configs

    sig = {"q_ptr": "*bf16", "kv_ptr": "*bf16", "out_ptr": "*bf16", "wo_ptr": "*fp32", "wml_ptr": "*fp32",
           "lock_ptr": "*i32", "seqlen_ptr": "*i32", "M": "i32", "qk_scale_log2": "fp32"}
    from pi05_vllm.ops.expert_attn import AttnConfig

    cfgs = attn_configs() if full else [DEFAULT_ATTN_CONFIG, AttnConfig(16, 64, 8, 8, 2), AttnConfig(16, 32, 8, 8, 2)]
    for c in cfgs:
        m_pad = -(-120 // c.block_m) * c.block_m
        coop_ok = 256 % c.splits == 0 and ((256 // c.splits) & (256 // c.splits - 1)) == 0
        variants = [(True, False, 1, False, False), (True, True, 1, False, False)]  # pdl, preload, blocks, bal, coop
        if not full:
            variants = [(False, False, 1, False, False)] + variants
            for nb in (2, 3):
                variants.append((True, True, nb, True, False))
            if coop_ok:
                variants += [(True, True, 1, False, True), (True, True, 2, True, True), (False, False, 1, True, True)]
        if TARGET.arch < 90:  # no PDL (and so no preload) below sm_90
            variants = sorted({(False, False, 1, bal, coop) for _, _, _, bal, coop in variants})
        for pdl, pre, nb, bal, coop in variants:
            sg = dict(sig, coop_ptr="*i32") if coop else sig
            k = compile_kernel(_expert_attn_kernel, sg,
                               dict(D=256, BLOCK_M=c.block_m, BLOCK_N=c.block_n, SPLITS=c.splits, M_PAD=m_pad, PDL=pdl,
                                    PRELOAD=pre, SUFFIX=15, PRE_BLOCKS=nb, BALANCED=bal, COOP=coop,
                                    **({} if coop else {"coop_ptr": None})),
                               c.num_warps, c.num_stages,
                               f"expert attention {tuple(c)} pdl={pdl} preload={pre}x{nb} balanced={bal} coop={coop}")
            if k is not None and k.metadata.shared > 99 * 1024:
                FAILS.append(f"expert attention {tuple(c)} x{nb} shared memory")


def attn_sweep_cases():
    attn_cases(full=True)


def vit_cases(full: bool = False):
    """ops/vit_kernels: the GEMM at every SigLIP shape (default tile, or every sweep candidate with full=True, section
    vit_sweep) in bf16 and fp8 with the fused epilogues it runs with, LayerNorm with and without fp8 output, and the
    token quantisation."""
    from pi05_vllm.ops import vit_kernels as vk

    shapes = {"qkv": (3456, 1152, None, dict(HAS_BIAS=True, ACT=0, HAS_RES=False)),  # fp8: weights=q1v
              "o": (1152, 1152, False, dict(HAS_BIAS=True, ACT=0, HAS_RES=True)),
              "fc1": (4304, 1152, None, dict(HAS_BIAS=True, ACT=1, HAS_RES=False)),
              "fc2": (1152, 4304, None, dict(HAS_BIAS=True, ACT=0, HAS_RES=True)),
              "proj": (2048, 1152, False, dict(HAS_BIAS=True, ACT=0, HAS_RES=False))}
    for name, (n, k, fp8s, epi) in shapes.items():
        for fp8 in (((False, True) if TARGET.arch >= 89 else (False,)) if fp8s is None else (fp8s,)):
            for cfg in (vk.vit_configs(n, k, fp8) if full else [vk.vit_config(n, k, fp8)]):
                t = "*fp8e4nv" if fp8 else "*bf16"
                sig = {"a_ptr": t, "w_ptr": t, "c_ptr": "*bf16", "bias_ptr": "*bf16", "res_ptr": "*bf16",
                       "as_ptr": "*fp32" if fp8 else "*bf16", "ws_ptr": "*fp32" if fp8 else "*bf16", "M": "i32",
                       "N": "i32", "K": "i32", "stride_am": "i32", "stride_wn": "i32", "stride_cm": "i32"}
                c = dict(BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k, GROUP_M=cfg.group_m, FP8=fp8,
                         EVEN_K=k % cfg.block_k == 0, QUANT_OUT=False, qs_ptr=None, A_GROUP=0, **epi)
                sig2 = dict(sig, stride_qs="i32", stride_as="i32")
                kern = compile_kernel(vk._vit_gemm_kernel, sig2, c, cfg.num_warps, cfg.num_stages,
                                      f"vit_gemm {name} fp8={fp8} cfg={tuple(cfg)}",
                                      div16=("M", "N", "K", "stride_am", "stride_wn", "stride_cm"))
                if kern is not None and kern.metadata.shared > 99 * 1024:
                    FAILS.append(f"vit_gemm {name} {tuple(cfg)} shared memory")
    if TARGET.arch >= 89:
        # kernels=group: fc1 stores E4M3 codes with per-(row, 128 columns) scales; fc2 consumes them per K group
        g = vk.GROUP
        for name, (n, k, epi, mode) in {"fc1_group": (4304, 1152, dict(HAS_BIAS=True, ACT=1, HAS_RES=False), "out"),
                                        "fc2_group": (1152, 4304, dict(HAS_BIAS=True, ACT=0, HAS_RES=True), "in")}.items():
            cfg = vk.vit_config(n, k, True, quant_out=g if mode == "out" else 0, group=g if mode == "in" else 0)
            sig = {"a_ptr": "*fp8e4nv", "w_ptr": "*fp8e4nv", "c_ptr": "*fp8e4nv" if mode == "out" else "*bf16",
                   "bias_ptr": "*bf16", "res_ptr": "*bf16", "as_ptr": "*fp32", "ws_ptr": "*fp32", "M": "i32", "N": "i32",
                   "K": "i32", "stride_am": "i32", "stride_wn": "i32", "stride_cm": "i32", "stride_qs": "i32",
                   "stride_as": "i32"}
            c = dict(BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k, GROUP_M=cfg.group_m, FP8=True,
                     EVEN_K=k % cfg.block_k == 0, QUANT_OUT=mode == "out", A_GROUP=g if mode == "in" else 0, **epi)
            if mode == "out":
                sig["qs_ptr"] = "*fp32"
            else:
                c["qs_ptr"] = None
            kern = compile_kernel(vk._vit_gemm_kernel, sig, c, cfg.num_warps, cfg.num_stages,
                                  f"vit_gemm {name} cfg={tuple(cfg)}", div16=("M", "N", "K", "stride_am", "stride_wn",
                                                                               "stride_cm"))
            if kern is not None and kern.metadata.shared > 99 * 1024:
                FAILS.append(f"vit_gemm {name} {tuple(cfg)} shared memory")
    if full:
        return
    for cfg in vk.VIT_ATTN_CONFIGS:  # PI05_VIT_ATTN: 2 images x 256 patches, 16 heads of 72
        kern = compile_kernel(vk._vit_attn_kernel, {"qkv_ptr": "*bf16", "out_ptr": "*bf16", "scale_log2": "fp32"},
                              dict(SEQ=256, D_MODEL=1152, HD=72, BLOCK_M=cfg.block_m, D0=64, D1=16), cfg.num_warps, 1,
                              f"vit_attention {tuple(cfg)}")
        if kern is not None and kern.metadata.shared > 99 * 1024:
            FAILS.append(f"vit_attention {tuple(cfg)} shared memory")
    for quant in ((False, True) if TARGET.arch >= 89 else (False,)):
        compile_kernel(vk._layer_norm_kernel, {"x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16", "out_ptr": "*bf16",
                                               "q_ptr": "*fp8e4nv" if quant else "*bf16",
                                               "s_ptr": "*fp32" if quant else "*bf16", "N": "i32", "eps": "fp32"},
                       dict(BLOCK=2048, QUANT=quant), 4, 1, f"vit layer_norm quant={quant}")
    if TARGET.arch >= 89:
        compile_kernel(vk._token_quant_kernel, {"x_ptr": "*bf16", "q_ptr": "*fp8e4nv", "s_ptr": "*fp32", "N": "i32"},
                       dict(BLOCK=8192), 8, 1, "vit token_quant N=4304")


def vit_sweep_cases():
    vit_cases(full=True)


def splitk_sweep_cases():
    splitk_cases(full=True)


def vitpar_cases():
    """Lever vitpar: the SigLIP GEMM and LayerNorm with a layer axis, at the tuned tiles, and the group's small kernels."""
    from pi05_vllm.ops import vit_kernels as vk

    for n, k, fp8, act, res in ((3456, 1152, True, 0, False), (3456, 1152, False, 0, False), (1152, 1152, False, 0, True),
                                (4304, 1152, True, 1, False), (1152, 4304, True, 0, True)):
        if fp8 and TARGET.arch < 89:
            continue
        for layers in (False, True):
            c = vk.vit_config(n, k, fp8)
            t = "*fp8e4nv" if fp8 else "*bf16"
            sig = {"a_ptr": t, "w_ptr": t, "c_ptr": "*bf16", "bias_ptr": "*bf16", "res_ptr": "*bf16",
                   "as_ptr": "*fp32" if fp8 else "*bf16", "ws_ptr": "*fp32" if fp8 else "*bf16", "stride_qs": "i32",
                   "stride_as": "i32", "stride_gr": "i32",
                   **{x: "i32" for x in ("M", "N", "K", "stride_am", "stride_wn", "stride_cm")}}
            compile_kernel(vk._vit_gemm_kernel, sig,
                           dict(BLOCK_M=c.block_m, BLOCK_N=c.block_n, BLOCK_K=c.block_k, GROUP_M=c.group_m, FP8=fp8,
                                HAS_BIAS=True, ACT=act, HAS_RES=res, EVEN_K=k % c.block_k == 0, QUANT_OUT=False,
                                qs_ptr=None, A_GROUP=0, LAYERS=layers), c.num_warps, c.num_stages,
                           f"vit_gemm {n}x{k} fp8={fp8} layers={layers}",
                           div16=("M", "N", "K", "stride_am", "stride_wn", "stride_cm"))
    for quant in ((False, True) if TARGET.arch >= 89 else (False,)):
        for layers in (False, True):
            compile_kernel(vk._layer_norm_kernel,
                           {"x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16", "out_ptr": "*bf16",
                            "q_ptr": "*fp8e4nv" if quant else "*bf16", "s_ptr": "*fp32" if quant else "*bf16",
                            "N": "i32", "eps": "fp32", "M": "i32", "rows_gx": "i32"},
                           dict(BLOCK=2048, QUANT=quant, LAYERS=layers), 4, 1, f"layer_norm quant={quant} layers={layers}")
    for g in (2, 3):
        for shared in (False, True):
            compile_kernel(vk._par_sum_kernel, {"x_ptr": "*bf16", "xs_ptr": "*bf16", "ys_ptr": "*bf16", "M": "i32",
                                                "N": "i32"}, dict(BLOCK=2048, G=g, SHARED=shared), 4, 1,
                           f"par_sum g={g} shared={shared}")
    compile_kernel(vk._par_inputs_kernel, {"x_ptr": "*bf16", "p_ptr": "*bf16", "out_ptr": "*bf16", "M": "i32",
                                           "N": "i32"}, dict(BLOCK=2048), 4, 1, "par_inputs")


def prefetch_cases():
    """ops/l2_prefetch.py at both eviction policies (the expert's side stream, bench/prefix_prefetch.py)."""
    from pi05_vllm.ops import l2_prefetch as lp

    for policy in ("evict_last", "evict_first", ""):
        compile_kernel(lp._l2_prefetch_kernel, {**{f"p{i}": "*i32" for i in range(4)}, **{f"n{i}": "i64" for i in range(4)},
                                                "sink_ptr": "*i32"}, dict(BLOCK=4096, POLICY=policy), 8, 1, f"prefetch {policy or 'evict_normal'}")


def w4a8_cases():
    """ops/w4a8.py: the lin4 W4A8 GEMM (with fused bias/GELU/residual epilogues), W4A16 int4_g128 GEMM (SM87 Orin +
    universal fallback), plain FP8 GEMM, and the split-K epilogue kernel."""
    from pi05_vllm.ops import w4a8

    if TARGET.arch >= 89:  # FP8 tensor cores exist from SM89 (Ada/Hopper/Blackwell) on
        for bm, bn, bk, split, nw, ns in ((64, 128, 64, 1, 4, 3), (64, 128, 128, 1, 8, 3), (128, 128, 64, 1, 8, 3),
                                          (64, 256, 64, 1, 8, 3), (64, 64, 128, 4, 4, 3), (64, 64, 64, 4, 4, 4),
                                          (64, 32, 128, 2, 4, 3), (64, 128, 64, 8, 4, 3)):
            epi = (dict(HAS_BIAS=False, ACT=0, HAS_RES=False),
                   dict(HAS_BIAS=True, ACT=1, HAS_RES=False),
                   dict(HAS_BIAS=True, ACT=0, HAS_RES=True)) if split == 1 else (dict(HAS_BIAS=False, ACT=0, HAS_RES=False),)
            for ep in epi:
                compile_kernel(w4a8._lin4_gemm_kernel,
                               {"a_ptr": "*fp8e4nv", "w_ptr": "*i32", "b_ptr": "*u8",
                                "c_ptr": "*fp32" if split > 1 else "*bf16", "bias_ptr": "*bf16", "res_ptr": "*bf16",
                                "as_ptr": "*fp32", "ws_ptr": "*fp32",
                                **{x: "i32" for x in ("M", "N", "KS", "stride_am", "stride_wn", "stride_bn", "stride_cm")}},
                               dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split > 1, LIN4=True, **ep), nw, ns,
                               f"lin4 {bm}x{bn}x{bk} split={split} w{nw} s{ns} act={ep['ACT']} res={ep['HAS_RES']}",
                               div16=("M", "N", "KS", "stride_am", "stride_wn", "stride_bn", "stride_cm"))
        for bm, bn, bk, split, nw, ns in ((64, 128, 128, 1, 4, 3), (64, 256, 128, 1, 8, 3), (64, 64, 128, 4, 4, 3),
                                          (64, 128, 64, 2, 4, 4), (64, 128, 128, 8, 8, 3)):
            compile_kernel(w4a8._lin4_gemm_kernel,
                           {"a_ptr": "*fp8e4nv", "w_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv",
                            "c_ptr": "*fp32" if split > 1 else "*bf16", "bias_ptr": "*bf16", "res_ptr": "*bf16",
                            "as_ptr": "*fp32", "ws_ptr": "*fp32",
                            **{x: "i32" for x in ("M", "N", "KS", "stride_am", "stride_wn", "stride_bn", "stride_cm")}},
                           dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split > 1, LIN4=False,
                                HAS_BIAS=False, ACT=0, HAS_RES=False), nw, ns,
                           f"fp8 {bm}x{bn}x{bk} split={split} w{nw} s{ns}",
                           div16=("M", "N", "KS", "stride_am", "stride_wn", "stride_bn", "stride_cm"))
    # W4A16 (int4_g128 + bf16): compiles on EVERY arch including SM87 Orin!
    for bm, bn, bk, split, nw, ns in ((64, 128, 64, 1, 4, 3), (64, 64, 64, 4, 4, 3), (64, 64, 128, 2, 4, 3)):
        epi = (dict(HAS_BIAS=False, ACT=0, HAS_RES=False),
               dict(HAS_BIAS=True, ACT=1, HAS_RES=False),
               dict(HAS_BIAS=True, ACT=0, HAS_RES=True)) if split == 1 else (dict(HAS_BIAS=False, ACT=0, HAS_RES=False),)
        for ep in epi:
            compile_kernel(w4a8._w4a16_gemm_kernel,
                           {"a_ptr": "*bf16", "w_ptr": "*u8", "ws_ptr": "*fp32",
                            "c_ptr": "*fp32" if split > 1 else "*bf16", "bias_ptr": "*bf16", "res_ptr": "*bf16",
                            **{x: "i32" for x in ("M", "N", "KS", "stride_am", "stride_wn", "stride_ws", "stride_cm")}},
                           dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split > 1, **ep), nw, ns,
                           f"w4a16 {bm}x{bn}x{bk} split={split} w{nw} s{ns} act={ep['ACT']} res={ep['HAS_RES']}",
                           div16=("M", "N", "KS", "stride_am", "stride_wn", "stride_cm"))
    for scale, a_only in ((True, False), (True, True), (False, False)):
        compile_kernel(w4a8._split_sum_kernel,
                       {"p_ptr": "*fp32", "c_ptr": "*bf16", "bias_ptr": "*bf16", "res_ptr": "*bf16",
                        "as_ptr": "*fp32", "ws_ptr": "*fp32", "M": "i32", "N": "i32"},
                       dict(BLOCK=1024, SPLIT=4, SCALE=scale, HAS_BIAS=True, ACT=0, HAS_RES=True,
                            A_ONLY_SCALE=a_only), 4, 1,
                       f"split_sum scale={scale} a_only={a_only}")


def int8_cases():
    """ops/int8_gemm.py: W8A8 INT8 Tensor-Core GEMM and fused quantizers (compiles on SM87 Orin and newer)."""
    from pi05_vllm.ops import int8_gemm as i8

    for bm, bn, bk, split, nw, ns in (
        (64, 128, 64, 1, 4, 3),
        (128, 128, 64, 1, 8, 3),
        (64, 64, 64, 4, 4, 3),
        (64, 64, 64, 2, 4, 3),
    ):
        epi = (
            (
                dict(HAS_BIAS=False, ACT=0, HAS_RES=False),
                dict(HAS_BIAS=True, ACT=1, HAS_RES=False),
                dict(HAS_BIAS=True, ACT=0, HAS_RES=True),
            )
            if split == 1
            else (dict(HAS_BIAS=False, ACT=0, HAS_RES=False),)
        )
        for ep in epi:
            compile_kernel(
                i8._int8_gemm_kernel,
                {
                    "a_ptr": "*i8",
                    "w_ptr": "*i8",
                    "c_ptr": "*fp32" if split > 1 else "*bf16",
                    "bias_ptr": "*bf16",
                    "res_ptr": "*bf16",
                    "as_ptr": "*fp32",
                    "ws_ptr": "*fp32",
                    **{x: "i32" for x in ("M", "N", "KS", "stride_am", "stride_wn", "stride_cm")},
                },
                dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split > 1, EVEN_K=True, **ep),
                nw,
                ns,
                f"int8 {bm}x{bn}x{bk} split={split} w{nw} s{ns} act={ep['ACT']} res={ep['HAS_RES']}",
                div16=("M", "N", "KS", "stride_am", "stride_wn", "stride_cm"),
            )
    for pdl in PDL_CHOICES:
        for res in (False, True):
            compile_kernel(
                i8._add_rmsnorm_int8_kernel,
                {"x_ptr": "*bf16", "res_ptr": "*bf16", "w_ptr": "*fp32", "q_ptr": "*i8", "s_ptr": "*fp32", "N": "i32", "eps": "fp32"},
                dict(HAS_RES=res, BLOCK=2048, PDL=pdl),
                8,
                1,
                f"add_rmsnorm_int8 res={res} pdl={pdl}",
            )
        compile_kernel(
            i8._gelu_mul_int8_kernel,
            {"gu_ptr": "*bf16", "q_ptr": "*i8", "s_ptr": "*fp32", "D": "i32"},
            dict(BLOCK=16384, PDL=pdl),
            16,
            1,
            f"gelu_mul_int8 pdl={pdl}",
        )
    compile_kernel(
        i8._layer_norm_int8_kernel,
        {"x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16", "q_ptr": "*i8", "s_ptr": "*fp32", "N": "i32", "eps": "fp32"},
        dict(BLOCK=2048),
        4,
        1,
        "layer_norm_int8",
    )
    # W4A8-INT8 (`int4_g128` unpacked to int8 x `int8_token` on native INT8 Tensor Cores; SM87 Orin+)
    for bm, bn, bk, split, nw, ns in (
        (64, 128, 64, 1, 4, 3),
        (64, 64, 128, 4, 4, 3),
        (64, 64, 64, 2, 4, 3),
    ):
        epi = (
            (
                dict(HAS_BIAS=False, ACT=0, HAS_RES=False),
                dict(HAS_BIAS=True, ACT=1, HAS_RES=False),
                dict(HAS_BIAS=True, ACT=0, HAS_RES=True),
            )
            if split == 1
            else (dict(HAS_BIAS=False, ACT=0, HAS_RES=False),)
        )
        for ep in epi:
            compile_kernel(
                i8._w4a8_int8_gemm_kernel,
                {
                    "a_ptr": "*i8",
                    "w_ptr": "*u8",
                    "ws_ptr": "*fp32",
                    "c_ptr": "*fp32" if split > 1 else "*bf16",
                    "bias_ptr": "*bf16",
                    "res_ptr": "*bf16",
                    "as_ptr": "*fp32",
                    **{x: "i32" for x in ("M", "N", "KS", "stride_am", "stride_wn", "stride_ws", "stride_cm")},
                },
                dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split > 1, **ep),
                nw,
                ns,
                f"w4a8_int8 {bm}x{bn}x{bk} split={split} w{nw} s{ns} act={ep['ACT']} res={ep['HAS_RES']}",
                div16=("M", "N", "KS", "stride_am", "stride_wn", "stride_cm"),
            )
    # Fused patch_embed, 2-camera varlen vit attention, and batched KV-only RoPE stash
    from pi05_vllm.ops import rope_stash as rs
    from pi05_vllm.ops import vit_kernels as vk

    compile_kernel(
        vk._patch_embed_kernel,
        {"pix_ptr": "*u8", "w_ptr": "*bf16", "b_ptr": "*fp32", "pos_ptr": "*fp32", "out_ptr": "*bf16",
         **{x: "i32" for x in ("M", "N", "stride_wn", "stride_pos", "stride_cm")}},
        dict(GRID=16, PATCH=14, K_REAL=588, K_PAD=640, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64),
        4, 2, "patch_embed 64x64x64",
        div16=("M", "N", "stride_wn", "stride_pos", "stride_cm"),
    )
    for s0, s1, bm in ((64, 64, 16), (64, 128, 16)):
        compile_kernel(
            vk._vit_attn_2cam_kernel,
            {"qkv_ptr": "*bf16", "out_ptr": "*bf16", "scale_log2": "fp32"},
            dict(S0=s0, S1=s1, D_MODEL=1152, HD=72, BLOCK_M=bm, BLOCK_N=64, D0=64, D1=16),
            4, 1, f"vit_attn_2cam ({s0},{s1}) bm={bm}",
        )
    for pdl in PDL_CHOICES:
        compile_kernel(
            rs._rope_stash_kv_batch_kernel,
            {"kv_in_ptr": "*bf16", "pos_ptr": "*i64", "cos_ptr": "*fp32", "sin_ptr": "*fp32", "kv_out_ptr": "*bf16",
             **{x: "i32" for x in ("kv_in_stride", "kv_layer_stride", "kv_out_stride", "max_pos", "num_slots")}},
            dict(HEAD_DIM=256, PDL=pdl),
            4, 1, f"rope_stash_kv_batch pdl={pdl}",
        )
    compile_kernel(
        i8._int8_token_quant_kernel,
        {"x_ptr": "*bf16", "q_ptr": "*i8", "s_ptr": "*fp32", "N": "i32"},
        dict(BLOCK=4096),
        8,
        1,
        "int8_token_quant",
    )


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        sys.exit("run with CUDA_VISIBLE_DEVICES= (empty): this check must not touch a GPU")
    args = sys.argv[1:]
    arches = [int(os.environ.get("AOT_ARCH", "120"))]
    if "--arches" in args:
        idx = args.index("--arches")
        arches = [int(a.removeprefix("sm_")) for a in args[idx + 1].split(",") if a]
        args = args[:idx] + args[idx + 2:]
    default_which = ["skinny_fused", "lane", "act_quant", "nodes", "nodes_sweep", "splitk", "attn", "vit", "vitpar", "w4a8", "int8", "prefetch"]
    which = args or default_which
    total_fails = []
    for arch in arches:
        TARGET = GPUTarget("cuda", arch, 32)
        PDL_CHOICES = (False, True) if TARGET.arch >= 90 else (False,)
        FAILS = []
        print(f"=== AOT target sm_{arch} ===", flush=True)
        for w in which:
            if arch < 89 and w in ("act_quant",):  # SM87 Orin has no FP8
                continue
            globals()[f"{w}_cases"]()
        print(f"sm_{arch}: {len(FAILS)} failed" + (": " + "; ".join(FAILS) if FAILS else ""), flush=True)
        total_fails.extend(f"sm_{arch}:{f}" for f in FAILS)
    sys.exit(1 if total_fails else 0)
