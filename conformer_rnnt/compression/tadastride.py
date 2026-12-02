"""Dense TadaStride aligner adapted from Lee and Jung's MIT release.

Upstream commit 99503f8beeb98241d98045a313f709dd97d9a0f5, model/aligner.py.
See third_party/tadastride/LICENSE. Input uses the recognizer's (B, T, D) layout.
"""

import math

import torch
from torch import Tensor, nn

from conformer_rnnt.encoder import ConformerEncoder


class TadaStride(nn.Module):
    def __init__(self, dim: int, stride: int, sigma_square: float = 5.0):
        super().__init__()
        if type(stride) is not int or stride < 1:
            raise ValueError("TadaStride needs a positive integer stride")
        if not math.isfinite(sigma_square) or sigma_square <= 0:
            raise ValueError("sigma_square must be finite and positive")
        self.stride = stride
        self.sigma_square = sigma_square
        self.score = nn.Conv1d(dim, 1, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, frames: Tensor, lengths: Tensor):
        time = frames.shape[1]
        if time < 1 or lengths.shape != (frames.size(0),) or torch.any((lengths < 1) | (lengths > time)):
            raise ValueError("Expected one positive valid frame count per utterance")
        index = torch.arange(time, device=frames.device)
        valid = index[None, :] < lengths[:, None]
        frames = frames.masked_fill(~valid[:, :, None], 0.0)
        logits = self.score(frames.transpose(1, 2)).squeeze(1)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        # Upstream subtracts the first cumulative score. Summing from t=1
        # directly is equivalent and avoids cancellation. A common log shift
        # cancels in normalization; a singleton has position zero.
        movable = valid & (index[None, :] > 0)
        logits = logits.masked_fill(~movable, -torch.inf)
        maximum = logits.amax(dim=1, keepdim=True)
        maximum = torch.where(lengths[:, None] > 1, maximum, 0.0)
        cumulative = (logits - maximum).exp().cumsum(dim=1)
        output_lengths = (lengths + self.stride - 1) // self.stride
        positions = (cumulative / cumulative[:, -1:].clamp_min(1.0)) * (output_lengths[:, None] - 1)
        grid = torch.arange((time + self.stride - 1) // self.stride, device=frames.device)
        energy = -self.sigma_square * (grid[None, :, None] - positions[:, None, :]).square()
        alignment = energy.masked_fill(~valid[:, None, :], -torch.inf).softmax(dim=-1)
        alignment = alignment.masked_fill(grid[None, :, None] >= output_lengths[:, None, None], 0.0)
        pooled = torch.bmm(alignment.to(frames.dtype), frames)
        penalty = ((positions[:, 1:] - positions[:, :-1] - 1).relu() * valid[:, 1:]).sum(1)
        return pooled, output_lengths, penalty / (lengths - 1).clamp_min(1)


class TadaStrideEncoder(ConformerEncoder):
    """Replace the acoustic stack with one aligner; the Conformer uses stride 1."""

    def __init__(self, *, stride, sigma_square, **encoder_options):
        super().__init__(**encoder_options)
        self.aligner = TadaStride(encoder_options["input_dim"], stride, sigma_square)

    def forward_with_penalty(self, frames, lengths):
        # Torchaudio builds its attention mask from the longest valid sequence.
        # Drop the shared padding before allocating the dense alignment.
        frames, lengths, penalty = self.aligner(frames[:, : lengths.max()], lengths)
        encoded, lengths = super().forward(frames, lengths)
        return encoded, lengths, penalty

    def forward(self, frames, lengths):
        encoded, lengths, _ = self.forward_with_penalty(frames, lengths)
        return encoded, lengths
