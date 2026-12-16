#!/usr/bin/env python
"""Where the host time of one inference goes (CPU work outside the GPU phases).

  scripts/gpu_run.sh python bench/host_profile.py
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pathlib
import pstats
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def med(fn, n=50):
    ts = []
    for i in range(n):
        t = time.perf_counter()
        fn(i)
        ts.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(ts), 3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "checkpoints/pi05_droid_vllm"))
    p.add_argument("--top", type=int, default=45)
    args = p.parse_args()
    from vllm import PoolingParams

    from pi05_vllm.engine import make_llm
    from pi05_vllm.io_processor import Pi05DroidCodec
    from pi05_vllm.samples import droid_observation

    llm = make_llm(args.model)
    codec = Pi05DroidCodec(args.model, llm.llm_engine.model_config.hf_config)
    obs = [droid_observation(i) for i in range(8)]
    prompts = [codec.prompt(codec.observation(o)) for o in obs]

    def plugin(i):
        return llm.encode({"data": {**obs[i % 8], "seed": i}}, pooling_task="plugin", use_tqdm=False)

    def raw(i):
        params = PoolingParams(task="token_embed", extra_kwargs={"seed": i})
        return llm.encode(prompts[i % 8], pooling_params=params, pooling_task="token_embed", use_tqdm=False)

    for i in range(20):
        plugin(i)
        raw(i)
    print("codec.observation+prompt ms:", med(lambda i: codec.prompt(codec.observation(obs[i % 8]))))
    print("raw encode (no IOProcessor) ms:", med(raw))
    print("plugin encode ms:", med(plugin))

    prof = cProfile.Profile()
    prof.enable()
    for i in range(30):
        plugin(i)
    prof.disable()
    for key in ("tottime", "cumulative"):
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats(key).print_stats(args.top)
        print(f"==== by {key} (30 calls) ====")
        print("\n".join(line[:220] for line in s.getvalue().splitlines()[:args.top + 12]))


if __name__ == "__main__":
    main()
