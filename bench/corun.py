#!/usr/bin/env python
"""Phase 0: can the first expert step overlap the prefix (the "wavefront" idea)?

Proxy with the real weight volumes: stream A runs 18 prefix-shaped layers (qkv, o, gate_up, down at M tokens,
bf16 cuBLAS, distinct weights per layer: 3.6 GB), stream B runs one expert step (18 layers of the tuned
skinny kernels at M=16 with PDL, 623 MB). We time A alone, B alone and both forked inside one CUDA graph.
gain = T_A + T_B - T_AB; the wavefront is worth building only if gain >= 30% of T_B (the plan's kill rule).
A 4-bit prefix streams ~4x fewer bytes, so the same run with K-shortened weights (one quarter of the
bytes, same M) approximates the low-bit end state.

  scripts/gpu_run.sh python bench/corun.py --out results/phase0_corun.json
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from bench._phase0_common import Results, guarded  # noqa: E402

PREFIX = {"qkv": (2560, 2048), "o": (2048, 2048), "gate_up": (32768, 2048), "down": (2048, 16384)}
EXPERT = {"qkv": (2560, 1024), "o": (1024, 2048), "gate_up": (8192, 1024), "down": (1024, 4096)}


def _time_graph(body, iters=20) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase0_corun.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    res = Results(args.out)
    from pi05_vllm.ops.skinny_gemm import config_for, prepare_workspace, skinny_gemm

    ew = [{k: torch.randn(n, kk, device=dev, dtype=torch.bfloat16) * 0.02 for k, (n, kk) in EXPERT.items()}
          for _ in range(18)]
    xe = {k: torch.randn(16, kk, device=dev, dtype=torch.bfloat16) for k, (n, kk) in EXPERT.items()}
    cfgs = {k: config_for(n, kk) for k, (n, kk) in EXPERT.items()}
    for k, (n, kk) in EXPERT.items():
        if cfgs[k] is not None:
            prepare_workspace(dev, n, cfgs[k])

    def expert_step():
        for layer in ew:
            for k, w in layer.items():
                if cfgs[k] is not None:
                    skinny_gemm(xe[k], w, cfgs[k], pdl=True)
                else:
                    F.linear(xe[k], w)

    for m in (186, 378):
        for frac, label in ((1, "bf16_bytes"), (4, "quarter_bytes")):
            def run(m=m, frac=frac):
                pw = [{k: torch.randn(n, kk // frac, device=dev, dtype=torch.bfloat16) * 0.02
                       for k, (n, kk) in PREFIX.items()} for _ in range(18)]
                xp = {k: torch.randn(m, kk // frac, device=dev, dtype=torch.bfloat16) for k, (n, kk) in PREFIX.items()}

                def prefix():
                    for layer in pw:
                        for k, w in layer.items():
                            F.linear(xp[k], w)

                side = torch.cuda.Stream()

                def both():
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        expert_step()
                    prefix()
                    torch.cuda.current_stream().wait_stream(side)

                ta, tb, tab = _time_graph(prefix), _time_graph(expert_step), _time_graph(both)
                pw = []
                torch.cuda.empty_cache()
                gain = ta + tb - tab
                return {"prefix_us": round(ta, 1), "expert_step_us": round(tb, 1), "corun_us": round(tab, 1),
                        "gain_us": round(gain, 1), "gain_over_step": round(gain / tb, 3),
                        "wavefront_worth_building": gain >= 0.3 * tb}

            r = guarded(res, ("corun", f"M{m}", label), run)
            print(f"M={m} {label}: {r}", flush=True)


if __name__ == "__main__":
    main()
