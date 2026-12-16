"""pi0.5 (openpi) as a vLLM 0.31 out-of-tree model.

vLLM loads `register()` in every process through the `vllm.general_plugins`
entry point (see pyproject.toml). It must be idempotent and cheap: it only
registers the HF config class and a *lazy* model reference, so importing this
package does not import torch/vLLM model code.
"""

ARCH = "Pi05ForActionPrediction"
MODEL_TYPE = "pi05"


def register() -> None:
    from transformers import AutoConfig

    from pi05_vllm.config import Pi05Config

    AutoConfig.register(MODEL_TYPE, Pi05Config, exist_ok=True)

    from vllm import ModelRegistry

    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "pi05_vllm.model:Pi05ForActionPrediction")
