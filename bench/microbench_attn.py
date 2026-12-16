#!/usr/bin/env python
"""Expert attention microbenchmark: FA2 (15 single-query sequences) vs the Triton split-KV kernel.

hot: 18 layer stashes (10 MB, L2-resident); cold: stashes cycling through > 3x L2.
  scripts/gpu_run.sh python bench/microbench_attn.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.microbench_gemm import graph_time_us  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prefix-lens", default="530,575,700")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    from pi05_vllm.ops.expert_attn import (
        AttnConfig,
        ExpertAttention,
        TritonExpertAttention,
        expert_attention_reference,
    )

    dev = torch.device("cuda")
    slots, h, nh, d = 1040, 15, 8, 256
    torch.manual_seed(0)
    pools = {
        "hot": torch.randn(18, slots, 2 * d, device=dev).to(torch.bfloat16),
        "cold": torch.randn(400, slots, 2 * d, device=dev).to(torch.bfloat16),
    }
    q = torch.randn(h, nh * d, device=dev).to(torch.bfloat16)
    configs = []
    for bm, bn, sp, nw, ns in itertools.product((16, 32, 64), (32, 64, 128), (1, 2, 4, 8, 16), (4, 8), (1, 2, 3)):
        if bm == 64 and nw == 4:
            continue
        if bn == 128 and bm == 64:
            continue
        configs.append(AttnConfig(bm, bn, sp, nw, ns))
    results = {}
    for plen in (int(x) for x in args.prefix_lens.split(",")):
        p_dev = torch.tensor([plen], dtype=torch.int32, device=dev)
        fa = ExpertAttention(num_slots=slots, horizon=h, num_heads=nh, head_dim=d, device=dev)
        fa.set_prefix_len(p_dev)
        ref = expert_attention_reference(q, pools["hot"][0], plen + h, nh, d)
        row = {}
        for pool_name, pool in pools.items():
            row[f"fa2_{pool_name}"] = round(graph_time_us(lambda kv: fa(q, kv), list(pool)), 2)
        timed = []
        for cfg in configs:
            att = TritonExpertAttention(config=cfg, num_slots=slots, horizon=h, num_heads=nh, head_dim=d, device=dev)
            att.set_prefix_len(p_dev)
            try:
                out = att(q, pools["hot"][0])
            except Exception:
                continue
            err = (out.float() - ref.float()).abs().max().item()
            if not err < 2e-2:
                print("WRONG", plen, cfg, err, flush=True)
                continue
            t = graph_time_us(lambda kv: att(q, kv), list(pools["hot"]), iters=10)
            timed.append((t, cfg, att))
        timed.sort(key=lambda r: r[0])
        for t, cfg, att in timed[:5]:
            row.setdefault("triton_top5_hot", []).append(f"{t:.2f}us {tuple(cfg)}")
            row.setdefault("triton_top5_cold", []).append(
                f"{graph_time_us(lambda kv: att(q, kv), list(pools['cold'])):.2f}us {tuple(cfg)}"
            )
        results[plen] = row
        print(plen, json.dumps(row), flush=True)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
