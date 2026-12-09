"""Input encodings: everything the network sees is [T, B, n_in].

Images arrive from `neuron_baseline.data` as [B, 1, 28, 28] in [0, 1] and are
rate- or direct-encoded. Temporal datasets (temporal_data.py) arrive as
[B, T, C] sequences, already in time, and use encoding "sequence".
"""
from __future__ import annotations

import torch


def rate_encode(images: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Bernoulli rate coding: x_j[t] ~ Bernoulli(pixel_j), independent per step.

    Returns [T, B, n_in]. Uses the global torch RNG (seeded by seed_everything).
    """
    p = images.flatten(1).clamp(0.0, 1.0)
    return torch.bernoulli(p.unsqueeze(0).expand(num_steps, *p.shape))


def direct_encode(images: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Same analog pixel values at every step (snnTorch Tutorial 6 input path)."""
    p = images.flatten(1)
    return p.unsqueeze(0).expand(num_steps, *p.shape).contiguous()


def sequence_encode(seq: torch.Tensor, num_steps: int) -> torch.Tensor:
    """[B, T, C] sequence -> [T, B, C], first num_steps steps.

    SHD batches are binary spike rasters; WISDM batches are z-scored gyroscope
    values injected as input current. A shorter num_steps (the test-time step
    sweep) sees only the beginning of the sequence; a longer one pads silence.
    """
    x = seq.transpose(0, 1)
    T = x.shape[0]
    if num_steps <= T:
        return x[:num_steps].contiguous()
    pad = x.new_zeros(num_steps - T, *x.shape[1:])
    return torch.cat([x, pad], dim=0)


def encode(images: torch.Tensor, num_steps: int, kind: str) -> torch.Tensor:
    if kind == "rate":
        return rate_encode(images, num_steps)
    if kind == "direct":
        return direct_encode(images, num_steps)
    if kind == "sequence":
        return sequence_encode(images, num_steps)
    raise ValueError(f"unknown encoding {kind!r}")
