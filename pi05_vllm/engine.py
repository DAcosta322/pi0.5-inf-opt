"""Engine settings for pi0.5 serving (single robot, batch 1), shared by scripts, benchmarks and servers.

Equivalent `vllm serve` flags: see scripts/serve.sh.
"""

from __future__ import annotations

import os
from typing import Any

# Prefix CUDA graphs (PIECEWISE): P = 512 image tokens + 1..200 text tokens, padded up to a multiple of 16.
DEFAULT_CAPTURE_SIZES = list(range(528, 784, 16))


def compilation_config(
    *, capture_sizes: list[int] | None = None, encoder_graph: bool = True, extra: dict | None = None
) -> dict[str, Any]:
    cc: dict[str, Any] = {
        "cudagraph_mode": "PIECEWISE",
        "cudagraph_capture_sizes": list(capture_sizes or DEFAULT_CAPTURE_SIZES),
        "cudagraph_mm_encoder": encoder_graph,  # SigLIP + projector as one CUDA graph
    }
    cc.update(extra or {})
    return cc


def engine_kwargs(
    model: str,
    *,
    eager: bool = False,
    capture_sizes: list[int] | None = None,
    encoder_graph: bool = True,
    extra_compilation: dict | None = None,
    gpu_memory_utilization: float = 0.3,
    **overrides: Any,
) -> dict[str, Any]:
    # PI05_GPU_MEMORY_UTILIZATION overrides every caller's fraction: on a 24 GB L4 (bench/proxy_job.sh, 2026-12-19)
    # the default 0.3 is less than the 6.3 GB of weights.
    gpu_memory_utilization = float(os.environ.get("PI05_GPU_MEMORY_UTILIZATION", gpu_memory_utilization))
    kw: dict[str, Any] = dict(
        model=model,
        runner="pooling",
        io_processor_plugin="pi05_droid",
        dtype="bfloat16",
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=0,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=eager,
        compilation_config=None
        if eager
        else compilation_config(capture_sizes=capture_sizes, encoder_graph=encoder_graph, extra=extra_compilation),
        disable_log_stats=True,
        attention_config={"flash_attn_version": 2},  # what the fast lane mirrors; vLLM's own choice on the RTX PRO 6000
    )
    kw.update(overrides)
    return kw


def make_llm(model: str, **kwargs: Any):
    """In-process engine (no engine-core subprocess: lowest latency for one client)."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM

    return LLM(**engine_kwargs(model, **kwargs))
