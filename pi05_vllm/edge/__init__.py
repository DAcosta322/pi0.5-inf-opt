"""Standalone zero-vLLM π0.5 edge runtime (`EdgeEngine`, `EdgePolicy`, and weight loader).

Designed for Jetson AGX Thor (`sm_110`), RTX PRO 6000 Blackwell (`sm_120`), Ada L4/L40S (`sm_89`),
and best-effort Jetson AGX Orin (`sm_87`) with zero `vllm` dependency.

Example:
    >>> from pi05_vllm.edge import EdgePolicy
    >>> from pi05_vllm.manifest import resolve_preset
    >>> preset = resolve_preset("a17")
    >>> with EdgePolicy(preset["model"], lossy=preset["lossy"]) as policy:
    ...     actions = policy.infer(obs)["actions"]  # float64 [15, 8]
"""

from pi05_vllm.edge.loader import EdgeWeights, load_edge_weights
from pi05_vllm.edge.preprocess import prepare_images_u8, resize_with_pad_gpu
from pi05_vllm.edge.runtime import EdgeEngine, EdgePolicy

__all__ = [
    "EdgeEngine",
    "EdgePolicy",
    "EdgeWeights",
    "load_edge_weights",
    "prepare_images_u8",
    "resize_with_pad_gpu",
]
