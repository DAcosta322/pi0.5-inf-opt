#!/usr/bin/env python
"""Executable CLI wrapper for `pi05_vllm.serve` (re-exports public serving symbols for backwards compatibility)."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pi05_vllm.serve import (  # noqa: E402
    A17_LEVERS,
    DerivativePolicy,
    FastPolicy,
    ReadyFlag,
    StrictService,
    VllmPolicy,
    build_parser,
    configure_logging,
    kernel_flags,
    main,
    serve,
)

__all__ = [
    "A17_LEVERS",
    "DerivativePolicy",
    "FastPolicy",
    "ReadyFlag",
    "StrictService",
    "VllmPolicy",
    "build_parser",
    "configure_logging",
    "kernel_flags",
    "main",
    "serve",
]

if __name__ == "__main__":
    main()
