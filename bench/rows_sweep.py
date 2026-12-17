#!/usr/bin/env python
"""Prefix time against its row count, in the real lane (2026-12-16): tokens=random:N image tokens plus the prompt's 48-row
bucket, FP8 (q1v), one pass, with CUTLASS (the lane's choice up to 256 rows) and cuBLAS for gate_up. The GEMM kernels work
in 128-row tiles, so some row counts may cost little more than smaller ones.
  python bench/rows_sweep.py --out results/rows_sweep.json   (after bench/kernel_flags.sh)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="80,128,144,160,176,192,208,224,256,336")
    p.add_argument("--out", default=str(ROOT / "results/rows_sweep.json"))
    args = p.parse_args()
    from bench.prefix_prefetch import patch
    from pi05_vllm.engine import make_llm
    from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.lossy import LossyConfig
    from pi05_vllm.samples import client_side, droid_frames

    ckpt = str(ROOT / "checkpoints/pi05_droid_vllm")
    llm = make_llm(ckpt)
    codec = Pi05DroidCodec(ckpt, llm.llm_engine.model_config.hf_config)
    res = {}
    for n in [int(x) for x in args.tokens.split(",")] + [128]:
        lane = Pi05FastPath.from_llm(llm, lossy=LossyConfig.parse(
            f"tokens=random:{n},weights=q1v,kernels=best,depth=skip:1,schedule=euler1"))
        imgs, ids = FastDroidPolicy(lane, codec).prepare(client_side(droid_frames()[0]))
        tb = lane.bucket(len(ids))
        r = {"rows": lane.n_img + tb}
        for arm in ("cutlass", "cublas"):
            if arm == "cublas":
                patch(lane, 0, "evict_last", cublas=True)
            lane.graphs.pop(tb, None)
            lane.infer(imgs, ids, seed=0)
            st = lane.profile_stages(len(ids), iters=300)
            r[arm] = {k: round(st[k], 4) for k in ("prefix", "denoise", "total")}
        res[f"{n}{' again' if str(n) in res else ''}"] = r
        print(n, r, flush=True)
        pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
        del lane


if __name__ == "__main__":
    main()
