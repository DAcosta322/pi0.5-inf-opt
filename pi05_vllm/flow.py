"""Flow-matching timestep schedule and sinusoidal time embeddings matching OpenPI π0.5 (zero vLLM dependency)."""

from __future__ import annotations

import math

import numpy as np
import torch


def flow_timesteps(num_steps: int) -> list[float]:
    """openpi sample_actions: time = 1.0; while time >= -dt/2: ...; time += dt, all in fp32."""
    dt = np.float32(-1.0 / num_steps)
    t = np.float32(1.0)
    out = []
    while t >= -dt / np.float32(2):
        out.append(float(t))
        t = np.float32(t + dt)
    assert len(out) == num_steps, out
    return out


def posemb_sincos(pos: torch.Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """openpi pi0.posemb_sincos in fp32 (JAX x64 is off)."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float32, device=pos.device)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid = pos.float()[:, None] * (1.0 / period * 2 * math.pi)[None, :]
    return torch.cat([torch.sin(sinusoid), torch.cos(sinusoid)], dim=-1)
