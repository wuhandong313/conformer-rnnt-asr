"""Absolute input positions and rotary attention in original Mel coordinates."""

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MelRotaryPositions:
    """Per-batch RoPE shared by layers that keep the same query time coordinates."""

    def __init__(self, centers: Tensor, head_dim: int) -> None:
        if head_dim % 2:
            raise ValueError("rope_mel requires an even attention head dimension")
        # Prefix sums of integer Mel frame IDs stay exact even on long utterances.
        self.prefix = F.pad(centers.cumsum(1), (1, 0))
        channels = torch.arange(0, head_dim, 2, device=centers.device, dtype=torch.float32)
        self.inv_freq = (-math.log(10000.0) * channels / head_dim).exp()
        self.query_phases = self._phases(centers)

    def _phases(self, positions: Tensor) -> Tuple[Tensor, Tensor]:
        angles = positions[:, None, :, None].float() * self.inv_freq
        return angles.cos(), angles.sin()

    @staticmethod
    def _rotate(x: Tensor, phases: Tuple[Tensor, Tensor]) -> Tensor:
        cos, sin = (t.to(x.dtype) for t in phases)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def rotate(self, q: Tensor, k: Tensor, cuts: Tensor, counts: Tensor) -> Tuple[Tensor, Tensor]:
        """Use the same spans and uniform weights as the layer's pooled keys."""
        totals = self.prefix.gather(1, cuts).diff(dim=1)
        positions = totals.float() / counts.clamp_min(1)
        return self._rotate(q, self.query_phases), self._rotate(k, self._phases(positions))

    def rotate_dense(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """Full attention uses the same original Mel positions for queries and keys."""
        return self._rotate(q, self.query_phases), self._rotate(k, self.query_phases)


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
    raise ValueError("Use model.position_encoding none, sinusoidal or rope_mel on a supported offline encoder")
