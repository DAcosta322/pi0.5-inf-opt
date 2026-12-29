"""π0.5 (`pi05_droid` & `pi05_libero`) inference optimization and serving package.

This package supports two execution modes:
  1. Standalone zero-vLLM Edge Runtime (`pi05_vllm.edge`, `pi05_vllm.serve`, `pi05_vllm.ipc_shm`):
     Direct safetensors + quantization-artifact loader, CUDA-graph inference engine, architecture-aware
     Triton kernels (`pi05_vllm.ops`), hardened WebSocket/SHM policy server, and preset manifest CLI.
  2. Out-of-tree vLLM 0.31 Plugin (`register()`):
     Loaded automatically by vLLM via the `vllm.general_plugins` entry point in `pyproject.toml`.

IMPORTANT: Keep top-level imports zero-cost and lazy (never import `torch` or `vllm` here), because
vLLM imports this package and invokes `register()` in every worker process.
"""

ARCH = "Pi05ForActionPrediction"
MODEL_TYPE = "pi05"


def register() -> None:
    """Register `Pi05Config` with HuggingFace AutoConfig and `Pi05ForActionPrediction` with vLLM."""
    from transformers import AutoConfig

    from pi05_vllm.config import Pi05Config

    AutoConfig.register(MODEL_TYPE, Pi05Config, exist_ok=True)

    from vllm import ModelRegistry

    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "pi05_vllm.model:Pi05ForActionPrediction")
