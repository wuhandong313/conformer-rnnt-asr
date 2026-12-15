"""All-frame Gate7 pooling immediately after the Mel projection, before layer one."""

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from conformer_rnnt.compression.coverage_gate import choose_centers


def pool_by_center(frames: Tensor, logits: Tensor, valid: Tensor, selected: Tensor,
                   max_count: int) -> Tensor:
    """Assign each frame to its closest center, breaking midpoint ties to the left.

    Each group has its own softmax. Padding contributes neither mass nor signal.
    No tensor of shape [batch, time, centers] is materialized.
    """
    batch, time, width = frames.shape
    positions = torch.arange(time, device=frames.device).expand(batch, time)
    centers = positions.masked_fill(~selected, time).sort(dim=1).values[:, :max_count]
    # A boundary is the last frame of the group to its left.
    cuts = (centers[:, :-1] + centers[:, 1:]) // 2
    cuts = cuts.masked_fill(centers[:, 1:] == time, time)
    groups = torch.searchsorted(cuts.contiguous(), positions.contiguous())

    scores = logits.float().masked_fill(~valid, -torch.inf)
    peak = scores.new_full((batch, max_count), -torch.inf)
    peak.scatter_reduce_(1, groups, scores.detach(), reduce="amax")
    # An empty row has no finite maximum. Mask before exponentiation.
    shifted = (scores - peak.gather(1, groups)).masked_fill(~valid, -torch.inf)
    mass = shifted.exp()
    denom = torch.zeros_like(peak).scatter_add_(1, groups, mass)
    weights = mass / denom.gather(1, groups).clamp_min(1.0)
    values = frames * weights.to(frames.dtype).unsqueeze(-1)
    bank = frames.new_zeros((batch, max_count, width))
    return bank.scatter_add_(1, groups.unsqueeze(-1).expand_as(values), values)


class ProjectedGate7(nn.Module):
    """Score all seven-frame windows and learn a separate pooling logit per frame."""

    def __init__(self, feature_dim: int, hidden_dim: int, head_dim: int, keep_fraction: float):
        super().__init__()
        self.keep_fraction = keep_fraction
        self.shared = nn.Sequential(nn.Linear(7 * feature_dim, hidden_dim), nn.SiLU())

        def head():
            return nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.SiLU(), nn.Linear(head_dim, 1))

        self.score_head = head()
        self.weight_head = head()
        self.record_indices = False
        self.last_indices = None
        self.policy_log_prob: Optional[Tensor] = None

    def forward(self, frames: Tensor, lengths: Tensor):
        batch, time, width = frames.shape
        sizes = lengths.tolist()
        if len(sizes) != batch or any(n < 0 or n > time for n in sizes):
            raise ValueError("Invalid projected frame lengths")
        counts = [max(1, int(n * self.keep_fraction + 0.5)) if n else 0 for n in sizes]
        self.last_lengths = dict(input=sizes, output=counts)
        self.last_candidate_lengths = sizes
        self.last_anchor_lengths = [0] * batch
        self.last_indices = None
        self.policy_log_prob = None
        result = lengths.new_tensor(counts)
        max_count = max(counts, default=0)
        if not max_count:
            if self.record_indices:
                self.last_indices = dict(centres=[[] for _ in sizes], retained=[[] for _ in sizes])
            return frames[:, :0], result

        valid = torch.arange(time, device=frames.device)[None, :] < lengths.to(frames.device)[:, None]
        frames = frames.masked_fill(~valid.unsqueeze(-1), 0)
        padded = F.pad(frames, (0, 0, 3, 3))
        windows = padded.unfold(1, 7, 1).transpose(2, 3).reshape(batch, time, 7 * width)
        hidden = self.shared(windows)
        scores = self.score_head(hidden).squeeze(-1)
        logits = self.weight_head(hidden).squeeze(-1)
        selected, self.policy_log_prob = choose_centers(
            scores, valid, result.to(frames.device), self.training,
        )
        if self.record_indices:
            self.last_indices = dict(
                centres=[list(range(n)) for n in sizes],
                retained=[row.nonzero().flatten().tolist() for row in selected],
            )
        return pool_by_center(frames, logits, valid, selected, max_count), result
