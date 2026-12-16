"""Add-on modules trained against the frozen policy; defined in pi05_vllm/addons.py, which the serving fast lane also
loads (levers head= and compress=)."""

from pi05_vllm.addons import SamplerHead, TokenCompressor  # noqa: F401
