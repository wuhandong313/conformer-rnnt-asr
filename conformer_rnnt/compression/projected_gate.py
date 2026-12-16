"""Dual-head Gate7 pooling on projected Mel frames or Conformer layer outputs."""

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from conformer_rnnt.compression.coverage_gate import choose_centers, coverage_plan, pack_candidates
from conformer_rnnt.compression.detectors import adjacent_cosine_distances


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
    """Score eligible centers and learn a separate pooling logit for every frame."""

    def __init__(
        self, feature_dim: int, hidden_dim: int, head_dim: int,
        keep_fraction: Optional[float] = None, *, candidate_fraction: Optional[float] = None,
    ):
        super().__init__()
        if (keep_fraction is None) == (candidate_fraction is None):
            raise ValueError("Specify exactly one of keep_fraction and candidate_fraction")
        fraction = keep_fraction if keep_fraction is not None else candidate_fraction
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError("Gate7 retention must be in (0, 1]")
        self.keep_fraction = keep_fraction
        self.candidate_fraction = candidate_fraction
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
        if self.candidate_fraction is not None:
            with torch.no_grad():
                candidates, anchors, counts = coverage_plan(
                    adjacent_cosine_distances(frames), lengths, sizes, self.candidate_fraction,
                )
            self.last_candidate_lengths = [len(c) for c in candidates]
            self.last_anchor_lengths = [len(a) for a in anchors]
        else:
            counts = [max(1, int(n * self.keep_fraction + 0.5)) if n else 0 for n in sizes]
            self.last_candidate_lengths = sizes
            self.last_anchor_lengths = [0] * batch
        self.last_lengths = dict(input=sizes, output=counts)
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
        if self.candidate_fraction is not None:
            centers, existing, required = pack_candidates(candidates, anchors, frames.device)
            rows = torch.arange(batch, device=frames.device)[:, None]
            scores = self.score_head(hidden[rows, centers]).squeeze(-1)
            draws = result.to(frames.device) - required.sum(1)
            sampled, self.policy_log_prob = choose_centers(scores, existing & ~required, draws, self.training)
            # Padded entries also index frame zero. They must not overwrite a real fallback center.
            selected = torch.zeros_like(valid, dtype=torch.long)
            selected.scatter_add_(1, centers, (required | sampled).long())
            selected = selected.bool()
        else:
            scores = self.score_head(hidden).squeeze(-1)
            selected, self.policy_log_prob = choose_centers(
                scores, valid, result.to(frames.device), self.training,
            )
        logits = self.weight_head(hidden).squeeze(-1)
        if self.record_indices:
            self.last_indices = dict(
                centres=candidates if self.candidate_fraction is not None else [list(range(n)) for n in sizes],
                retained=[row.nonzero().flatten().tolist() for row in selected],
            )
        return pool_by_center(frames, logits, valid, selected, max_count), result
