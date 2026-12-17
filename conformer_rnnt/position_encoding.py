"""Sinusoidal positions for batch-first sequences."""

import math
from typing import Optional

import torch
from torch import Tensor, nn


def add_positions(states: Tensor) -> Tensor:
    """Build sin/cos pairs in FP32 and preserve the activation dtype."""
    dim = states.size(-1)
    pos = torch.arange(states.size(1), device=states.device, dtype=torch.float32)[:, None]
    channels = torch.arange(0, dim, 2, device=states.device, dtype=torch.float32)
    angles = pos * (-math.log(10000.0) * channels / dim).exp()
    embedding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :dim]
    return states + embedding.to(states.dtype)


class SinusoidalPositionEncoding(nn.Module):
    """Add positions once after subsampling, before the first Conformer layer."""

    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, states: Tensor, lengths: Tensor) -> Tensor:
        padding = torch.arange(states.size(1), device=states.device)[None, :] >= lengths[:, None]
        return self.dropout(add_positions(states)).masked_fill(padding.unsqueeze(-1), 0.0)


def make_position_encoding(kind: str, dropout: float) -> Optional[SinusoidalPositionEncoding]:
    if kind == "none":
        return None
    if kind == "sinusoidal":
        return SinusoidalPositionEncoding(dropout)
    raise ValueError("model.position_encoding must be none or sinusoidal")
